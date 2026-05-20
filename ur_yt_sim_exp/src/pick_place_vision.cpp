#include <memory>
#include <optional>
#include <array>
#include <algorithm>
#include <chrono>
#include <rclcpp/rclcpp.hpp>
#include <moveit/move_group_interface/move_group_interface.h>
#include <moveit/planning_scene_interface/planning_scene_interface.h>
#include <geometry_msgs/msg/pose.hpp>
#include <geometry_msgs/msg/point_stamped.hpp>
#include <tf2_geometry_msgs/tf2_geometry_msgs.hpp>
#include <tf2_ros/buffer.h>
#include <tf2_ros/transform_listener.h>
#include <shape_msgs/msg/solid_primitive.hpp>
#include <linkattacher_msgs/srv/attach_link.hpp>
#include <linkattacher_msgs/srv/detach_link.hpp>
#include <ur_yt_interfaces/srv/object_position.hpp>

const double VISION_Z_OFFSET = 0.18;   // wrist_3_link to fingertip offset


class PickAndPlaceVision
{
public:
    PickAndPlaceVision(rclcpp::Node::SharedPtr node)
        : move_group(node, "ur5_manipulator"),
          gripper(node, "robotiq_gripper"),
          planning_scene_interface(),
          logger(rclcpp::get_logger("PickAndPlaceVision")),
          tf_buffer_(node->get_clock()),
          tf_listener_(tf_buffer_, node),
          node_(node)
    {
        move_group.setPoseReferenceFrame("base_link");

        attach_client = node_->create_client<linkattacher_msgs::srv::AttachLink>("/ATTACHLINK");
        detach_client = node_->create_client<linkattacher_msgs::srv::DetachLink>("/DETACHLINK");
        vision_client = node_->create_client<ur_yt_interfaces::srv::ObjectPosition>("get_object_position");

        RCLCPP_INFO(logger, "Waiting for services...");
        attach_client->wait_for_service();
        detach_client->wait_for_service();
        vision_client->wait_for_service();
        RCLCPP_INFO(logger, "All services ready.");
    }

    // Returns {x, y, z, width} in base_link with VISION_Z_OFFSET applied, or nullopt on failure
    std::optional<std::array<double, 4>> getObjectPositionBase(const std::string& object_name)
    {
        auto request = std::make_shared<ur_yt_interfaces::srv::ObjectPosition::Request>();
        request->object_name = object_name;

        auto future = vision_client->async_send_request(request);
        if (rclcpp::spin_until_future_complete(node_, future) != rclcpp::FutureReturnCode::SUCCESS) {
            RCLCPP_ERROR(logger, "Vision service call failed");
            return std::nullopt;
        }

        auto result = future.get();
        if (!result->success) {
            RCLCPP_ERROR(logger, "Vision: no detection for '%s'", object_name.c_str());
            return std::nullopt;
        }

        geometry_msgs::msg::PointStamped point_cam, point_base;
        point_cam.header.frame_id = "camera_optical_link";
        point_cam.header.stamp    = node_->get_clock()->now();
        point_cam.point.x = result->x;
        point_cam.point.y = result->y;
        point_cam.point.z = result->z;

        try {
            auto transform = tf_buffer_.lookupTransform(
                "base_link", "camera_optical_link",
                tf2::TimePointZero, std::chrono::seconds(2));
            tf2::doTransform(point_cam, point_base, transform);
        } catch (const tf2::TransformException& e) {
            RCLCPP_ERROR(logger, "TF lookup failed: %s", e.what());
            return std::nullopt;
        }

        double x = point_base.point.x;
        double y = point_base.point.y;
        double z = point_base.point.z + VISION_Z_OFFSET;

        RCLCPP_INFO(logger, "Object in base_link: x=%.3f y=%.3f z=%.3f", x, y, z);

        // Sanity check — object must be in front of robot and above table
        if (x < 0.2 || z < 0.1 || z > 1.0) {
            RCLCPP_ERROR(logger, "Position sanity check failed — likely bad detection, aborting.");
            return std::nullopt;
        }

        return std::array<double, 4>{x, y, z, result->width};
    }

    void open_gripper()
    {
        gripper.setJointValueTarget("robotiq_85_left_knuckle_joint", 0.0);
        gripper.move();
    }

    void close_gripper(double object_width_meters)
    {
        // Robotiq 85: joint 0.0 = fully open (85mm), ~0.8 = fully closed
        double joint_val = (0.085 - object_width_meters) / 0.085 * 0.8;
        joint_val = std::clamp(joint_val, 0.0, 0.75);
        RCLCPP_INFO(logger, "Closing gripper to joint=%.3f for object width=%.3fm", joint_val, object_width_meters);
        gripper.setJointValueTarget("robotiq_85_left_knuckle_joint", joint_val);
        gripper.move();
    }

    bool pick(double x, double y, double z, double object_width_meters)
    {
        move_group.setStartStateToCurrentState();
        move_group.setMaxVelocityScalingFactor(1.0);
        move_group.setMaxAccelerationScalingFactor(1.0);
        move_group.setPlanningTime(300.0);
        move_group.allowReplanning(true);
        move_group.setGoalTolerance(0.03);

        tf2::Quaternion orientation;
        orientation.setRPY(-3.14, 0.0, -1.57);

        geometry_msgs::msg::Pose pick_pose;
        pick_pose.orientation = tf2::toMsg(orientation);
        pick_pose.position.x  = x;
        pick_pose.position.y  = y;
        pick_pose.position.z  = z;
        move_group.setPoseTarget(pick_pose, "wrist_3_link");

        moveit::planning_interface::MoveGroupInterface::Plan plan;
        bool success = (move_group.plan(plan) == moveit::core::MoveItErrorCode::SUCCESS);
        RCLCPP_INFO(logger, "Pick plan: %s", success ? "SUCCESS" : "FAILED");
        if (!success) return false;
        success = (move_group.move() == moveit::core::MoveItErrorCode::SUCCESS);
        RCLCPP_INFO(logger, "Pick execute: %s", success ? "SUCCESS" : "FAILED");
        if (!success) return false;

        close_gripper(object_width_meters);
        rclcpp::sleep_for(std::chrono::seconds(1));
        attachObject();
        rclcpp::sleep_for(std::chrono::seconds(1));
        return true;
    }

    void place()
    {
        move_group.setStartStateToCurrentState();
        move_group.setMaxVelocityScalingFactor(1.0);
        move_group.setMaxAccelerationScalingFactor(1.0);
        move_group.setPlanningTime(300.0);
        move_group.allowReplanning(true);
        move_group.setGoalTolerance(0.03);

        geometry_msgs::msg::Pose place_pose;
        tf2::Quaternion orientation;
        orientation.setRPY(-2.964, 0.0, -1.57);
        place_pose.orientation  = tf2::toMsg(orientation);
        place_pose.position.x   = 0.426;
        place_pose.position.y   = 0.383;
        place_pose.position.z   = 0.60;
        move_group.setPoseTarget(place_pose, "wrist_3_link");

        moveit::planning_interface::MoveGroupInterface::Plan plan;
        bool success = (move_group.plan(plan) == moveit::core::MoveItErrorCode::SUCCESS);
        RCLCPP_INFO(logger, "Place plan: %s", success ? "SUCCESS" : "FAILED");
        if (success) move_group.move();
    }

    void attachObject()
    {
        auto request = std::make_shared<linkattacher_msgs::srv::AttachLink::Request>();
        request->model1_name = "cobot";
        request->link1_name  = "wrist_3_link";
        request->model2_name = "red_ball";
        request->link2_name  = "link_0";

        auto future = attach_client->async_send_request(request);
        if (rclcpp::spin_until_future_complete(node_, future) == rclcpp::FutureReturnCode::SUCCESS)
            RCLCPP_INFO(logger, "Object attached.");
        else
            RCLCPP_ERROR(logger, "Failed to attach object.");
    }

    void detachObject()
    {
        auto request = std::make_shared<linkattacher_msgs::srv::DetachLink::Request>();
        request->model1_name = "cobot";
        request->link1_name  = "wrist_3_link";
        request->model2_name = "red_ball";
        request->link2_name  = "link_0";

        auto future = detach_client->async_send_request(request);
        if (rclcpp::spin_until_future_complete(node_, future) == rclcpp::FutureReturnCode::SUCCESS)
            RCLCPP_INFO(logger, "Object detached.");
        else
            RCLCPP_ERROR(logger, "Failed to detach object.");
    }

    void addCollisionObjects()
    {
        std::vector<moveit_msgs::msg::CollisionObject> objs(4);

        objs[0].id = "table1";
        objs[0].header.frame_id = "world";
        objs[0].primitives.resize(1);
        objs[0].primitives[0].type = shape_msgs::msg::SolidPrimitive::BOX;
        objs[0].primitives[0].dimensions = {0.608, 2.0, 1.0};
        objs[0].primitive_poses.resize(1);
        objs[0].primitive_poses[0].position.x = 0.576;
        objs[0].primitive_poses[0].position.y = 0.0;
        objs[0].primitive_poses[0].position.z = 0.5;
        objs[0].operation = moveit_msgs::msg::CollisionObject::ADD;

        objs[1].id = "wall1";
        objs[1].header.frame_id = "world";
        objs[1].primitives.resize(1);
        objs[1].primitives[0].type = shape_msgs::msg::SolidPrimitive::BOX;
        objs[1].primitives[0].dimensions = {0.5, 0.05, 0.5};
        objs[1].primitive_poses.resize(1);
        objs[1].primitive_poses[0].position.x = 0.5;
        objs[1].primitive_poses[0].position.y = 0.2;
        objs[1].primitive_poses[0].position.z = 1.25;
        objs[1].operation = moveit_msgs::msg::CollisionObject::ADD;

        objs[2].id = "wall2";
        objs[2].header.frame_id = "world";
        objs[2].primitives.resize(1);
        objs[2].primitives[0].type = shape_msgs::msg::SolidPrimitive::BOX;
        objs[2].primitives[0].dimensions = {0.5, 0.05, 0.5};
        objs[2].primitive_poses.resize(1);
        objs[2].primitive_poses[0].position.x = 0.5;
        objs[2].primitive_poses[0].position.y = 0.8;
        objs[2].primitive_poses[0].position.z = 1.25;
        objs[2].operation = moveit_msgs::msg::CollisionObject::ADD;

        objs[3].id = "basement";
        objs[3].header.frame_id = "world";
        objs[3].primitives.resize(1);
        objs[3].primitives[0].type = shape_msgs::msg::SolidPrimitive::CYLINDER;
        objs[3].primitives[0].dimensions = {0.8, 0.2};
        objs[3].primitive_poses.resize(1);
        objs[3].primitive_poses[0].position.x = 0.0;
        objs[3].primitive_poses[0].position.y = 0.0;
        objs[3].primitive_poses[0].position.z = 0.4;
        objs[3].operation = moveit_msgs::msg::CollisionObject::ADD;

        planning_scene_interface.applyCollisionObjects(objs);
        RCLCPP_INFO(logger, "Collision objects added to planning scene.");
    }

private:
    moveit::planning_interface::MoveGroupInterface move_group;
    moveit::planning_interface::MoveGroupInterface gripper;
    moveit::planning_interface::PlanningSceneInterface planning_scene_interface;
    rclcpp::Logger logger;

    tf2_ros::Buffer tf_buffer_;
    tf2_ros::TransformListener tf_listener_;

    rclcpp::Node::SharedPtr node_;
    rclcpp::Client<linkattacher_msgs::srv::AttachLink>::SharedPtr attach_client;
    rclcpp::Client<linkattacher_msgs::srv::DetachLink>::SharedPtr detach_client;
    rclcpp::Client<ur_yt_interfaces::srv::ObjectPosition>::SharedPtr vision_client;
};


int main(int argc, char** argv)
{
    rclcpp::init(argc, argv);
    auto node = std::make_shared<rclcpp::Node>("pick_and_place_vision_node");

    PickAndPlaceVision pap(node);

    pap.addCollisionObjects();
    rclcpp::sleep_for(std::chrono::seconds(1));

    pap.open_gripper();

    auto pos = pap.getObjectPositionBase("red ball");
    if (!pos) {
        RCLCPP_ERROR(rclcpp::get_logger("main"), "Vision failed — aborting.");
        rclcpp::shutdown();
        return 1;
    }

    bool picked = pap.pick((*pos)[0], (*pos)[1], (*pos)[2], (*pos)[3]);
    if (!picked) {
        RCLCPP_ERROR(rclcpp::get_logger("main"), "Pick failed — aborting.");
        rclcpp::shutdown();
        return 1;
    }
    rclcpp::sleep_for(std::chrono::seconds(1));

    pap.place();
    rclcpp::sleep_for(std::chrono::seconds(1));

    pap.open_gripper();
    rclcpp::sleep_for(std::chrono::seconds(1));

    pap.detachObject();

    rclcpp::shutdown();
    return 0;
}
