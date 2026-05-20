#include <memory>
#include <optional>
#include <array>
#include <algorithm>
#include <chrono>
#include <thread>
#include <map>
#include <string>

#include <rclcpp/rclcpp.hpp>
#include <rclcpp_action/rclcpp_action.hpp>
#include <rcutils/logging.h>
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
#include <ur_yt_interfaces/action/pick_place.hpp>

const double VISION_Z_OFFSET     = 0.18;
const double RETREAT_LIFT_M      = 0.15;   // vertical lift after pick to clear table-collision zone
constexpr int    ARM_RETRY_ATTEMPTS = 3;
constexpr double PLANNING_TIME_SEC  = 60.0;

// Maps object name → {gazebo_model_name, gazebo_link_name}
const std::map<std::string, std::pair<std::string, std::string>> OBJECT_LINKS = {
    {"red ball",   {"red_ball",  "link_0"}},
    {"green cube", {"cube_pick", "link_1"}},
    {"coke can",   {"coke_can",  "link"}},
};


class PickPlaceServer : public rclcpp::Node
{
public:
    using PickPlace = ur_yt_interfaces::action::PickPlace;
    using GoalHandle = rclcpp_action::ServerGoalHandle<PickPlace>;

    explicit PickPlaceServer(const rclcpp::NodeOptions & options = rclcpp::NodeOptions())
    : Node("pick_place_server", options)
    {
        action_server_ = rclcpp_action::create_server<PickPlace>(
            this, "pick_place",
            std::bind(&PickPlaceServer::handle_goal,     this, std::placeholders::_1, std::placeholders::_2),
            std::bind(&PickPlaceServer::handle_cancel,   this, std::placeholders::_1),
            std::bind(&PickPlaceServer::handle_accepted, this, std::placeholders::_1));

        attach_client_ = create_client<linkattacher_msgs::srv::AttachLink>("/ATTACHLINK");
        detach_client_ = create_client<linkattacher_msgs::srv::DetachLink>("/DETACHLINK");
        vision_client_ = create_client<ur_yt_interfaces::srv::ObjectPosition>("get_object_position");

        RCLCPP_INFO(get_logger(), "Waiting for services...");
        attach_client_->wait_for_service();
        detach_client_->wait_for_service();
        vision_client_->wait_for_service();
        RCLCPP_INFO(get_logger(), "All services ready.");
    }

    // Must be called after construction so shared_from_this() is valid
    void init_moveit()
    {
        (void)rcutils_logging_set_logger_level("moveit_robot_model.robot_model", RCUTILS_LOG_SEVERITY_FATAL);
        (void)rcutils_logging_set_logger_level("moveit_rdf_loader.rdf_loader",   RCUTILS_LOG_SEVERITY_FATAL);

        move_group_ = std::make_unique<moveit::planning_interface::MoveGroupInterface>(
            shared_from_this(), "ur5_manipulator");
        gripper_ = std::make_unique<moveit::planning_interface::MoveGroupInterface>(
            shared_from_this(), "robotiq_gripper");
        tf_buffer_   = std::make_unique<tf2_ros::Buffer>(get_clock());
        tf_listener_ = std::make_unique<tf2_ros::TransformListener>(*tf_buffer_, shared_from_this());

        move_group_->setPoseReferenceFrame("base_link");
        move_group_->setPlanningTime(PLANNING_TIME_SEC);
        move_group_->setGoalTolerance(0.03);
        move_group_->setMaxVelocityScalingFactor(1.0);
        move_group_->setMaxAccelerationScalingFactor(1.0);

        gripper_->setMaxVelocityScalingFactor(1.0);
        gripper_->setMaxAccelerationScalingFactor(1.0);

        addCollisionObjects();
        rclcpp::sleep_for(std::chrono::seconds(1));

        RCLCPP_INFO(get_logger(), "Pick & place server ready — awaiting goals.");
    }

private:
    // ── ROS interfaces ───────────────────────────────────────────────────────
    rclcpp_action::Server<PickPlace>::SharedPtr action_server_;
    rclcpp::Client<linkattacher_msgs::srv::AttachLink>::SharedPtr attach_client_;
    rclcpp::Client<linkattacher_msgs::srv::DetachLink>::SharedPtr detach_client_;
    rclcpp::Client<ur_yt_interfaces::srv::ObjectPosition>::SharedPtr vision_client_;

    std::unique_ptr<moveit::planning_interface::MoveGroupInterface> move_group_;
    std::unique_ptr<moveit::planning_interface::MoveGroupInterface> gripper_;
    std::unique_ptr<tf2_ros::Buffer> tf_buffer_;
    std::unique_ptr<tf2_ros::TransformListener> tf_listener_;
    moveit::planning_interface::PlanningSceneInterface planning_scene_interface_;

    // ── Action server callbacks ──────────────────────────────────────────────
    rclcpp_action::GoalResponse handle_goal(
        const rclcpp_action::GoalUUID &,
        std::shared_ptr<const PickPlace::Goal> goal)
    {
        if (OBJECT_LINKS.find(goal->object_name) == OBJECT_LINKS.end()) {
            RCLCPP_ERROR(get_logger(), "Unknown object '%s' — rejecting goal", goal->object_name.c_str());
            return rclcpp_action::GoalResponse::REJECT;
        }
        RCLCPP_INFO(get_logger(), "Accepted goal: pick '%s'", goal->object_name.c_str());
        return rclcpp_action::GoalResponse::ACCEPT_AND_EXECUTE;
    }

    rclcpp_action::CancelResponse handle_cancel(const std::shared_ptr<GoalHandle>)
    {
        RCLCPP_INFO(get_logger(), "Cancel requested");
        return rclcpp_action::CancelResponse::ACCEPT;
    }

    void handle_accepted(const std::shared_ptr<GoalHandle> goal_handle)
    {
        std::thread([this, goal_handle]() { execute(goal_handle); }).detach();
    }

    // ── Main execution ───────────────────────────────────────────────────────
    void execute(const std::shared_ptr<GoalHandle> goal_handle)
    {
        const std::string & object_name = goal_handle->get_goal()->object_name;
        auto result = std::make_shared<PickPlace::Result>();

        feedback(goal_handle, "Calling vision service...");
        auto pos = getObjectPosition(object_name);
        if (!pos) {
            result->success = false;
            result->message = "Vision failed — no detection";
            goal_handle->abort(result);
            return;
        }

        feedback(goal_handle, "Opening gripper...");
        open_gripper();

        feedback(goal_handle, "Planning and executing pick...");
        if (!pick((*pos)[0], (*pos)[1], (*pos)[2], (*pos)[3])) {
            result->success = false;
            result->message = "Pick failed — returning home";
            goal_handle->abort(result);
            returnHome();
            return;
        }

        feedback(goal_handle, "Attaching object...");
        attachObject(object_name);
        rclcpp::sleep_for(std::chrono::seconds(1));

        feedback(goal_handle, "Planning and executing place...");
        place();
        rclcpp::sleep_for(std::chrono::seconds(1));

        feedback(goal_handle, "Releasing object...");
        open_gripper();
        rclcpp::sleep_for(std::chrono::seconds(1));
        detachObject(object_name);

        feedback(goal_handle, "Returning to home position...");
        returnHome();

        result->success = true;
        result->message = "Pick and place completed successfully";
        goal_handle->succeed(result);
        RCLCPP_INFO(get_logger(), "Goal succeeded — ready for next instruction.");
    }

    void feedback(const std::shared_ptr<GoalHandle> & gh, const std::string & status)
    {
        auto fb = std::make_shared<PickPlace::Feedback>();
        fb->status = status;
        gh->publish_feedback(fb);
        RCLCPP_INFO(get_logger(), "[status] %s", status.c_str());
    }

    // ── Vision ───────────────────────────────────────────────────────────────
    // Returns {x, y, z, width} in base_link with VISION_Z_OFFSET applied
    std::optional<std::array<double, 4>> getObjectPosition(const std::string & object_name)
    {
        auto request = std::make_shared<ur_yt_interfaces::srv::ObjectPosition::Request>();
        request->object_name = object_name;

        auto future = vision_client_->async_send_request(request);
        future.wait();
        auto res = future.get();

        if (!res->success) {
            RCLCPP_ERROR(get_logger(), "Vision: no detection for '%s'", object_name.c_str());
            return std::nullopt;
        }

        geometry_msgs::msg::PointStamped point_cam, point_base;
        point_cam.header.frame_id = "camera_optical_link";
        point_cam.header.stamp    = get_clock()->now();
        point_cam.point.x = res->x;
        point_cam.point.y = res->y;
        point_cam.point.z = res->z;

        try {
            auto transform = tf_buffer_->lookupTransform(
                "base_link", "camera_optical_link",
                tf2::TimePointZero, std::chrono::seconds(2));
            tf2::doTransform(point_cam, point_base, transform);
        } catch (const tf2::TransformException & e) {
            RCLCPP_ERROR(get_logger(), "TF lookup failed: %s", e.what());
            return std::nullopt;
        }

        double x = point_base.point.x;
        double y = point_base.point.y;
        double z = point_base.point.z + VISION_Z_OFFSET;

        RCLCPP_INFO(get_logger(), "Object in base_link: x=%.3f y=%.3f z=%.3f width=%.3f",
            x, y, z, res->width);

        if (x < 0.2 || z < 0.1 || z > 1.0) {
            RCLCPP_ERROR(get_logger(), "Position sanity check failed — likely bad detection");
            return std::nullopt;
        }

        return std::array<double, 4>{x, y, z, res->width};
    }

    // ── Gripper (legacy-style: setJointValueTarget + move) ───────────────────
    void open_gripper()
    {
        RCLCPP_INFO(get_logger(), "Opening gripper...");
        gripper_->setJointValueTarget("robotiq_85_left_knuckle_joint", 0.0);
        gripper_->move();
    }

    void close_gripper(double object_width_meters)
    {
        // Robotiq 85: joint 0.0 = fully open (85mm), ~0.8 = fully closed
        double joint_val = (0.085 - object_width_meters) / 0.085 * 0.8;
        joint_val = std::clamp(joint_val, 0.0, 0.75);
        RCLCPP_INFO(get_logger(), "Closing gripper: joint=%.3f for width=%.3fm",
            joint_val, object_width_meters);
        gripper_->setJointValueTarget("robotiq_85_left_knuckle_joint", joint_val);
        gripper_->move();
    }

    // ── Motion ───────────────────────────────────────────────────────────────
    // Calls move() with retry. OMPL is randomized — a re-plan often succeeds
    // when the previous attempt aborted with start-state-in-collision.
    bool move_to_pose(const geometry_msgs::msg::Pose & pose, const std::string & eef_link)
    {
        move_group_->setPoseTarget(pose, eef_link);
        for (int attempt = 1; attempt <= ARM_RETRY_ATTEMPTS; ++attempt) {
            move_group_->setStartStateToCurrentState();
            auto code = move_group_->move();
            if (code == moveit::core::MoveItErrorCode::SUCCESS) return true;
            RCLCPP_WARN(get_logger(),
                "Arm move attempt %d/%d failed (code %d) — retrying",
                attempt, ARM_RETRY_ATTEMPTS, code.val);
            rclcpp::sleep_for(std::chrono::milliseconds(500));
        }
        return false;
    }

    bool pick(double x, double y, double z, double object_width_meters)
    {
        tf2::Quaternion q;
        q.setRPY(-3.14, 0.0, -1.57);
        geometry_msgs::msg::Pose pick_pose;
        pick_pose.orientation = tf2::toMsg(q);
        pick_pose.position.x  = x;
        pick_pose.position.y  = y;
        pick_pose.position.z  = z;

        if (!move_to_pose(pick_pose, "wrist_3_link")) {
            RCLCPP_ERROR(get_logger(), "Pick move failed after %d attempts", ARM_RETRY_ATTEMPTS);
            return false;
        }

        close_gripper(object_width_meters);
        rclcpp::sleep_for(std::chrono::seconds(1));
        return true;
    }

    // Move straight up from the pick location using a Cartesian path so the arm
    // lifts vertically (no joint-space twists). Same orientation as pick.
    void retreatFromPick(double x, double y, double z)
    {
        tf2::Quaternion q;
        q.setRPY(-3.14, 0.0, -1.57);
        geometry_msgs::msg::Pose lift_pose;
        lift_pose.orientation = tf2::toMsg(q);
        lift_pose.position.x  = x;
        lift_pose.position.y  = y;
        lift_pose.position.z  = z + RETREAT_LIFT_M;

        std::vector<geometry_msgs::msg::Pose> waypoints{lift_pose};
        moveit_msgs::msg::RobotTrajectory trajectory;
        const double eef_step       = 0.005;  // 5 mm interpolation step
        const double jump_threshold = 0.0;    // disable jump detection

        move_group_->setStartStateToCurrentState();
        double fraction = move_group_->computeCartesianPath(
            waypoints, eef_step, jump_threshold, trajectory);

        RCLCPP_INFO(get_logger(),
            "Cartesian retreat: %.1f%% of path computed", fraction * 100.0);

        if (fraction < 0.9) {
            RCLCPP_WARN(get_logger(),
                "Cartesian lift incomplete (%.1f%%) — falling back to joint-space plan",
                fraction * 100.0);
            if (!move_to_pose(lift_pose, "wrist_3_link")) {
                RCLCPP_WARN(get_logger(),
                    "Retreat-lift fallback failed — continuing to place anyway");
            }
            return;
        }

        move_group_->execute(trajectory);
    }

    void place()
    {
        tf2::Quaternion q;
        q.setRPY(-2.964, 0.0, -1.57);
        geometry_msgs::msg::Pose place_pose;
        place_pose.orientation = tf2::toMsg(q);
        place_pose.position.x  = 0.426;
        place_pose.position.y  = 0.383;
        place_pose.position.z  = 0.60;

        if (!move_to_pose(place_pose, "wrist_3_link")) {
            RCLCPP_ERROR(get_logger(), "Place move failed after %d attempts", ARM_RETRY_ATTEMPTS);
        }
    }

    void returnHome()
    {
        move_group_->setNamedTarget("home");
        for (int attempt = 1; attempt <= ARM_RETRY_ATTEMPTS; ++attempt) {
            RCLCPP_INFO(get_logger(), "Return home attempt %d/%d...", attempt, ARM_RETRY_ATTEMPTS);
            move_group_->setStartStateToCurrentState();
            if (move_group_->move() == moveit::core::MoveItErrorCode::SUCCESS) {
                RCLCPP_INFO(get_logger(), "Returned home.");
                return;
            }
            rclcpp::sleep_for(std::chrono::milliseconds(1000));
        }
        RCLCPP_ERROR(get_logger(), "Failed to return home after %d attempts", ARM_RETRY_ATTEMPTS);
    }

    // ── Attach / Detach ──────────────────────────────────────────────────────
    void attachObject(const std::string & object_name)
    {
        const auto & [model, link] = OBJECT_LINKS.at(object_name);
        auto request = std::make_shared<linkattacher_msgs::srv::AttachLink::Request>();
        request->model1_name = "cobot";
        request->link1_name  = "wrist_3_link";
        request->model2_name = model;
        request->link2_name  = link;
        auto future = attach_client_->async_send_request(request);
        future.wait();
        RCLCPP_INFO(get_logger(), "Object attached.");
    }

    void detachObject(const std::string & object_name)
    {
        const auto & [model, link] = OBJECT_LINKS.at(object_name);
        auto request = std::make_shared<linkattacher_msgs::srv::DetachLink::Request>();
        request->model1_name = "cobot";
        request->link1_name  = "wrist_3_link";
        request->model2_name = model;
        request->link2_name  = link;
        auto future = detach_client_->async_send_request(request);
        future.wait();
        RCLCPP_INFO(get_logger(), "Object detached.");
    }

    // ── Collision scene ──────────────────────────────────────────────────────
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

        planning_scene_interface_.applyCollisionObjects(objs);
        RCLCPP_INFO(get_logger(), "Collision objects added to planning scene.");
    }
};


int main(int argc, char ** argv)
{
    rclcpp::init(argc, argv);

    rclcpp::NodeOptions options;
    options.automatically_declare_parameters_from_overrides(true);
    options.parameter_overrides({rclcpp::Parameter("use_sim_time", true)});

    auto node = std::make_shared<PickPlaceServer>(options);

    // Executor must be spinning before init_moveit() so that service calls
    // (apply_planning_scene) and TF listener callbacks can be processed
    rclcpp::executors::MultiThreadedExecutor executor;
    executor.add_node(node);
    std::thread spin_thread([&executor]() { executor.spin(); });

    node->init_moveit();

    spin_thread.join();
    rclcpp::shutdown();
    return 0;
}
