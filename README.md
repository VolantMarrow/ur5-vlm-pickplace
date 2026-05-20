# UR5 VLM Pick-and-Place

A natural-language-driven pick-and-place system using a UR5 arm + Robotiq 2F-85 gripper in Gazebo, with Gemini 2.5 Flash for object detection.

A user says "pick up the red ball" → an LLM commander parses the instruction → a vision service finds the object via a Gemini bounding box + depth back-projection → a MoveIt2 action server plans and executes the pick-and-place.

## Stack

- ROS2 Humble
- Gazebo (Classic) + ros2_control
- MoveIt2 (OMPL + KDL)
- Gemini 2.5 Flash via `google-genai`

## Packages

| Package | Purpose |
|---|---|
| `ur_yt_sim_exp` | Simulation bringup, URDF, worlds, C++ task nodes |
| `ur5_camera_gripper_moveit_config_exp` | MoveIt2 config (SRDF, OMPL, kinematics) |
| `ur_yt_interfaces` | Custom service / action definitions |
| `ur_yt_vision` | Vision nodes: object position server, LLM commander |
| `ur_yt_motion` | Reference IK-only pick-and-place nodes |
| `ur_yt_sim` | Camera xacro |

## External dependencies

Clone these into the same `src/` directory as the packages from this repo:

- [IFRA_LinkAttacher](https://github.com/IFRA-Cranfield/IFRA_LinkAttacher) — Gazebo physics attach/detach
- [ros2_robotiq_gripper](https://github.com/PickNikRobotics/ros2_robotiq_gripper)
- [Universal_Robots_ROS2_Description](https://github.com/UniversalRobots/Universal_Robots_ROS2_Description)
- [Universal_Robots_ROS2_Gazebo_Simulation](https://github.com/UniversalRobots/Universal_Robots_ROS2_Gazebo_Simulation)

## Build

From the workspace root:

    colcon build
    source install/setup.bash

(Avoid `--symlink-install` — it conflicts with `linkattacher_msgs`.)

## Run

Terminal 1 — simulation:

    ros2 launch ur_yt_sim_exp spawn_ur5_camera_gripper_moveit.launch.py with_octomap:=false

Terminal 2 — vision server (requires `GEMINI_API_KEY`):

    export GEMINI_API_KEY=your_key
    ros2 run ur_yt_vision object_position_server

Terminal 3 — pick & place action server:

    ros2 run ur_yt_sim_exp pick_place_server

Terminal 4 — natural-language frontend:

    export GEMINI_API_KEY=your_key
    ros2 run ur_yt_vision llm_commander
    # > "pick up the green cube"

## Companion repo

Standalone Gemini VLM perception experiments (Jupyter notebook): [vlm-experiments](https://github.com/VolantMarrow/vlm-experiments)
