import math
import time
import rclpy
from rclpy.node import Node
from rclpy.action import ActionClient
from geometry_msgs.msg import PoseStamped, PointStamped, Pose
from shape_msgs.msg import SolidPrimitive
from trajectory_msgs.msg import JointTrajectoryPoint
from control_msgs.action import FollowJointTrajectory, GripperCommand
from moveit_msgs.msg import CollisionObject, PlanningScene
from moveit_msgs.srv import GetPositionIK, ApplyPlanningScene
from linkattacher_msgs.srv import AttachLink, DetachLink
from tf2_ros import Buffer, TransformListener
from tf2_geometry_msgs import do_transform_point
from ur_yt_interfaces.srv import ObjectPosition

GROUP_NAME   = 'ur5_manipulator'
IK_LINK_NAME = 'wrist_3_link'
FRAME_ID     = 'base_link'

ARM_JOINTS = [
    'shoulder_pan_joint',
    'shoulder_lift_joint',
    'elbow_joint',
    'wrist_1_joint',
    'wrist_2_joint',
    'wrist_3_joint',
]

ARM_ACTION     = '/joint_trajectory_controller/follow_joint_trajectory'
GRIPPER_ACTION = '/gripper_position_controller/gripper_cmd'
GRIPPER_CLOSE  = 0.2
GRIPPER_OPEN   = 0.0

ROBOT_MODEL = 'cobot'
ROBOT_LINK  = 'wrist_3_link'

PRE_PICK_Z_OFFSET = 0.05
VISION_Z_OFFSET   = 0.145  # distance from wrist_3_link to fingertip — positions gripper correctly over cube

PLACE_X, PLACE_Y, PLACE_Z          = 0.426, 0.383, 0.452
PLACE_ROLL, PLACE_PITCH, PLACE_YAW = -2.964, 0.0,  -1.5708

PICK_ROLL, PICK_PITCH, PICK_YAW = -3.14159, 0.0, -1.5708


def rpy_to_quaternion(roll, pitch, yaw):
    cy = math.cos(yaw * 0.5)
    sy = math.sin(yaw * 0.5)
    cp = math.cos(pitch * 0.5)
    sp = math.sin(pitch * 0.5)
    cr = math.cos(roll * 0.5)
    sr = math.sin(roll * 0.5)
    x = sr * cp * cy - cr * sp * sy
    y = cr * sp * cy + sr * cp * sy
    z = cr * cp * sy - sr * sp * cy
    w = cr * cp * cy + sr * sp * sy
    return x, y, z, w


class PickPlaceVision(Node):
    def __init__(self):
        super().__init__('pick_place_vision')

        self._tf_buffer   = Buffer()
        self._tf_listener = TransformListener(self._tf_buffer, self)

        self._ik_client      = self.create_client(GetPositionIK, '/compute_ik')
        self._scene_client   = self.create_client(ApplyPlanningScene, '/apply_planning_scene')
        self._arm_client     = ActionClient(self, FollowJointTrajectory, ARM_ACTION)
        self._gripper_client = ActionClient(self, GripperCommand, GRIPPER_ACTION)
        self._attach_client  = self.create_client(AttachLink, '/ATTACHLINK')
        self._detach_client  = self.create_client(DetachLink, '/DETACHLINK')
        self._vision_client  = self.create_client(ObjectPosition, 'get_object_position')

        self.get_logger().info('Waiting for services and action servers...')
        self._ik_client.wait_for_service()
        self._scene_client.wait_for_service()
        self._arm_client.wait_for_server()
        self._gripper_client.wait_for_server()
        self._attach_client.wait_for_service()
        self._detach_client.wait_for_service()
        self._vision_client.wait_for_service()
        self.get_logger().info('All ready.')

        # let TF buffer populate before the sequence starts
        time.sleep(1.0)

    def _make_box(self, frame_id, name, dims, pos):
        obj = CollisionObject()
        obj.header.frame_id = frame_id
        obj.id = name
        prim = SolidPrimitive()
        prim.type = SolidPrimitive.BOX
        prim.dimensions = list(dims)
        p = Pose()
        p.position.x, p.position.y, p.position.z = pos
        p.orientation.w = 1.0
        obj.primitives = [prim]
        obj.primitive_poses = [p]
        obj.operation = CollisionObject.ADD
        return obj

    def _make_cylinder(self, frame_id, name, height, radius, pos):
        obj = CollisionObject()
        obj.header.frame_id = frame_id
        obj.id = name
        prim = SolidPrimitive()
        prim.type = SolidPrimitive.CYLINDER
        prim.dimensions = [height, radius]
        p = Pose()
        p.position.x, p.position.y, p.position.z = pos
        p.orientation.w = 1.0
        obj.primitives = [prim]
        obj.primitive_poses = [p]
        obj.operation = CollisionObject.ADD
        return obj

    def add_collision_objects(self):
        scene = PlanningScene()
        scene.is_diff = True
        scene.world.collision_objects = [
            self._make_box('world', 'table1',   (0.608, 2.0,  1.0),  (0.576, 0.0, 0.5)),
            self._make_box('world', 'wall1',    (0.5,  0.05, 0.5),   (0.5,  0.2,  1.25)),
            self._make_box('world', 'wall2',    (0.5,  0.05, 0.5),   (0.5,  0.8,  1.25)),
            self._make_cylinder('world', 'basement', 0.8, 0.2,       (0.0,  0.0,  0.4)),
        ]
        req = ApplyPlanningScene.Request()
        req.scene = scene
        future = self._scene_client.call_async(req)
        rclpy.spin_until_future_complete(self, future)
        self.get_logger().info('Collision objects added to planning scene.')

    def get_object_position_base(self, object_name):
        req = ObjectPosition.Request()
        req.object_name = object_name

        future = self._vision_client.call_async(req)
        rclpy.spin_until_future_complete(self, future)

        result = future.result()
        if result is None or not result.success:
            self.get_logger().error('Vision service failed or returned no detection')
            return None

        point_cam = PointStamped()
        point_cam.header.frame_id = 'camera_optical_link'
        point_cam.header.stamp = self.get_clock().now().to_msg()
        point_cam.point.x = result.x
        point_cam.point.y = result.y
        point_cam.point.z = result.z

        try:
            transform = self._tf_buffer.lookup_transform(
                'base_link', 'camera_optical_link', rclpy.time.Time())
        except Exception as e:
            self.get_logger().error(f'TF lookup failed: {e}')
            return None
        point_base = do_transform_point(point_cam, transform)

        x = point_base.point.x
        y = point_base.point.y
        z = point_base.point.z + VISION_Z_OFFSET

        self.get_logger().info(
            f'Object in base_link: x={x:.3f} y={y:.3f} z={z:.3f}')
        return x, y, z

    def compute_ik(self, x, y, z, roll, pitch, yaw):
        qx, qy, qz, qw = rpy_to_quaternion(roll, pitch, yaw)

        pose = PoseStamped()
        pose.header.frame_id = FRAME_ID
        pose.header.stamp = self.get_clock().now().to_msg()
        pose.pose.position.x = x
        pose.pose.position.y = y
        pose.pose.position.z = z
        pose.pose.orientation.x = qx
        pose.pose.orientation.y = qy
        pose.pose.orientation.z = qz
        pose.pose.orientation.w = qw

        req = GetPositionIK.Request()
        req.ik_request.group_name       = GROUP_NAME
        req.ik_request.ik_link_name     = IK_LINK_NAME
        req.ik_request.pose_stamped     = pose
        req.ik_request.avoid_collisions = True
        req.ik_request.timeout.sec      = 0
        req.ik_request.timeout.nanosec  = 200_000_000  # 200 ms

        future = self._ik_client.call_async(req)
        rclpy.spin_until_future_complete(self, future)

        result = future.result()
        if result is None or result.error_code.val != 1:
            self.get_logger().error(
                f'IK failed with code: {result.error_code.val if result else "no result"}')
            return None

        joint_map = dict(zip(
            result.solution.joint_state.name,
            result.solution.joint_state.position,
        ))
        positions = [joint_map.get(j) for j in ARM_JOINTS]
        if None in positions:
            self.get_logger().error('IK solution missing one or more arm joints')
            return None
        return positions

    def move_arm(self, positions, duration=3.0):
        goal = FollowJointTrajectory.Goal()
        goal.trajectory.joint_names = ARM_JOINTS

        point = JointTrajectoryPoint()
        point.positions = positions
        point.time_from_start.sec = int(duration)
        point.time_from_start.nanosec = int((duration % 1) * 1e9)
        goal.trajectory.points = [point]

        future = self._arm_client.send_goal_async(goal)
        rclpy.spin_until_future_complete(self, future)

        goal_handle = future.result()
        if not goal_handle.accepted:
            self.get_logger().error('Arm goal rejected')
            return

        result_future = goal_handle.get_result_async()
        rclpy.spin_until_future_complete(self, result_future)
        self.get_logger().info('Arm move complete.')

    def move_gripper(self, position):
        goal = GripperCommand.Goal()
        goal.command.position   = position
        goal.command.max_effort = 50.0

        future = self._gripper_client.send_goal_async(goal)
        rclpy.spin_until_future_complete(self, future)

        goal_handle = future.result()
        if not goal_handle.accepted:
            self.get_logger().error('Gripper goal rejected')
            return

        result_future = goal_handle.get_result_async()
        rclpy.spin_until_future_complete(self, result_future)
        self.get_logger().info('Gripper move complete.')

    def attach_object(self, model, link):
        req = AttachLink.Request()
        req.model1_name = ROBOT_MODEL
        req.link1_name  = ROBOT_LINK
        req.model2_name = model
        req.link2_name  = link

        future = self._attach_client.call_async(req)
        rclpy.spin_until_future_complete(self, future)
        self.get_logger().info(f'Attached {model}::{link}')

    def detach_object(self, model, link):
        req = DetachLink.Request()
        req.model1_name = ROBOT_MODEL
        req.link1_name  = ROBOT_LINK
        req.model2_name = model
        req.link2_name  = link

        future = self._detach_client.call_async(req)
        rclpy.spin_until_future_complete(self, future)
        self.get_logger().info(f'Detached {model}::{link}')

    def execute_sequence(self):
        model = 'cube_pick'
        link  = 'link_1'

        self.add_collision_objects()

        self.get_logger().info('Opening gripper before approach...')
        self.move_gripper(GRIPPER_OPEN)

        self.get_logger().info('Getting object position from vision...')
        vision_result = self.get_object_position_base('green')
        if vision_result is None:
            self.get_logger().error('Vision failed — aborting sequence')
            return
        pick_x, pick_y, pick_z = vision_result

        self.get_logger().info('=== Step 1: Pre-pick ===')
        pos = self.compute_ik(pick_x, pick_y, pick_z + PRE_PICK_Z_OFFSET,
                              PICK_ROLL, PICK_PITCH, PICK_YAW)
        if pos is None:
            self.get_logger().error('IK failed at pre-pick — aborting sequence')
            return
        self.move_arm(pos)

        self.get_logger().info('=== Step 2: Pick ===')
        pos = self.compute_ik(pick_x, pick_y, pick_z,
                              PICK_ROLL, PICK_PITCH, PICK_YAW)
        if pos is None:
            self.get_logger().error('IK failed at pick — aborting sequence')
            return
        self.move_arm(pos)

        self.get_logger().info('=== Step 3: Close gripper + attach ===')
        self.move_gripper(GRIPPER_CLOSE)
        self.attach_object(model, link)

        self.get_logger().info('=== Step 4: Post-pick lift ===')
        pos = self.compute_ik(pick_x, pick_y, pick_z + PRE_PICK_Z_OFFSET,
                              PICK_ROLL, PICK_PITCH, PICK_YAW)
        if pos is None:
            self.get_logger().error('IK failed at post-pick lift — aborting sequence')
            return
        self.move_arm(pos)

        self.get_logger().info('=== Step 5: Place ===')
        pos = self.compute_ik(PLACE_X, PLACE_Y, PLACE_Z,
                              PLACE_ROLL, PLACE_PITCH, PLACE_YAW)
        if pos is None:
            self.get_logger().error('IK failed at place — aborting sequence')
            return
        self.move_arm(pos)

        self.get_logger().info('=== Step 6: Open gripper + detach ===')
        self.move_gripper(GRIPPER_OPEN)
        self.detach_object(model, link)

        self.get_logger().info('=== Step 7: Retreat ===')
        pos = self.compute_ik(PLACE_X, PLACE_Y, PLACE_Z + PRE_PICK_Z_OFFSET,
                              PLACE_ROLL, PLACE_PITCH, PLACE_YAW)
        if pos is None:
            self.get_logger().error('IK failed at retreat — aborting sequence')
            return
        self.move_arm(pos)

        self.get_logger().info('=== Sequence complete ===')


def main(args=None):
    rclpy.init(args=args)
    node = PickPlaceVision()
    node.execute_sequence()
    rclpy.shutdown()


if __name__ == '__main__':
    main()
