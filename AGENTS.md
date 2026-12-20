# Repository Guidelines

## Project Structure

The six Unitree projects under `开发工具/` build independently. Choose the component that owns the interface or robot model you are changing.

- `z1_sdk-master/` contains arm SDK headers, prebuilt libraries, and examples in `examples/` and `examples_py/`. The standalone arm controller and its configuration live in `z1_controller-master/`.
- `z1_ros-noetic/` contains ROS 1 arm packages for bringup, hardware integration, RViz, and MoveIt. `unitree_ros-master/` contains Gazebo plugins, worlds, and robot descriptions under `robots/`.
- `unitree_ros2-master/` contains ROS 2 message packages in `cyclonedds_ws/src/unitree/` and sample nodes in `example/`.
- `unitree_mujoco-main/` contains C++ and Python simulators. Scenes and meshes live in `unitree_robots/`, and Python integration checks live in `simulate_python/test/`.

## Build and Development

- From `开发工具/z1_sdk-master/`, run `cmake -S . -B build`, then `cmake --build build --target highcmd_basic` to compile the basic C++ arm example.
- From `开发工具/unitree_ros2-master/cyclonedds_ws/`, run `colcon build --packages-select unitree_go unitree_hg unitree_api` after configuring ROS 2 and Cyclone DDS. Source `install/setup.bash` before building nodes that consume those messages.
- From `开发工具/unitree_mujoco-main/simulate_python/`, run `python3 unitree_mujoco.py` with the simulator dependencies installed. Launch from this directory so the relative scene path in `config.py` resolves. Set `USE_JOYSTICK = 0` for a session without a gamepad.

## Coding Style and Naming

For ROS 2 C++, follow the component’s Google-based `.clang-format` and `.clang-tidy` configuration. Use four spaces for Python indentation. Follow adjacent filenames, such as `highcmd_basic.cpp` for SDK examples and `MotorCmd.msg` for ROS messages.

## Testing

For a Go2 simulation smoke test, start the simulator on loopback (`lo`, DDS domain 1). In a second terminal in `simulate_python/`, run `python3 test/test_unitree_sdk2.py`. Check for position and velocity output, then stop the continuous publisher with Ctrl+C. Name similar scripts `test_<behavior>.py`. No repository-wide coverage threshold is specified.

## Commits and Pull Requests

Use a component scope and an imperative subject, for example `fix(go2): correct simulated joint order`, following the scoped entries in the ROS 2 changelog. In the pull request, identify the affected package and robot, link any related issue, and report the build or simulation check you ran. Include a viewer screenshot when changing a scene or mesh.
