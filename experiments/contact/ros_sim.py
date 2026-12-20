"""Export and launch the Push-T scene through the local mujoco_ros2_control bridge."""
import argparse
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import xml.etree.ElementTree as ET

import mujoco as mj
import yaml

from run import HOME, PUSH, URDF, initialize, make_model

NAMES = [f"joint{i}" for i in range(1,7)] + ["left_slide", "right_slide"]


def export(directory, seed=100, gripper="parallel"):
    directory.mkdir(parents=True, exist_ok=True)
    m = make_model(PUSH,gripper=gripper)
    d, _ = initialize(m, PUSH, seed)
    scene = directory / "push_t.xml"
    mj.mj_saveLastXML(str(scene), m)
    root = ET.parse(scene).getroot()
    for actuator in root.find("actuator"):
        actuator.set("name", actuator.get("joint"))
    keyframes = ET.SubElement(root,"keyframe")
    def sequence(array):
        return " ".join(map(str,array.ravel()))
    ET.SubElement(keyframes, "key", name="ready", qpos=sequence(d.qpos), ctrl=sequence(d.ctrl),
                  mpos=sequence(d.mocap_pos), mquat=sequence(d.mocap_quat))
    ET.ElementTree(root).write(scene, encoding="unicode")
    reloaded = mj.MjModel.from_xml_path(str(scene))
    names = NAMES if gripper=="parallel" else NAMES[:6]+["jointGripper"]
    assert reloaded.nu == len(names) and reloaded.nkey == 1

    arm = ET.parse(URDF).getroot()
    for transmission in arm.findall("transmission"):
        arm.remove(transmission)
    if gripper=="unitree":
        arm.find("joint[@name='base_static_joint']/origin").set("xyz","0 0 .30")
        for child,parent,name,kind,offset in [
            ("gripperStator","link06","gripperStator","fixed",".051 0 0"),
            ("gripperMover","gripperStator","jointGripper","revolute",".049 0 0")]:
            ET.SubElement(arm,"link",name=child)
            joint=ET.SubElement(arm,"joint",name=name,type=kind)
            ET.SubElement(joint,"parent",link=parent)
            ET.SubElement(joint,"child",link=child)
            ET.SubElement(joint,"origin",xyz=offset)
            if kind=="revolute":
                ET.SubElement(joint,"axis",xyz="0 1 0")
                ET.SubElement(joint,"limit",lower="-1.57079633",upper="0",effort="4",velocity="3.1415")
    else:
        for side, sign in (("left",1),("right",-1)):
            child = side+"_finger"
            ET.SubElement(arm,"link", name=child)
            joint = ET.SubElement(arm,"joint",name=side+"_slide",type="prismatic")
            ET.SubElement(joint,"parent",link="link06")
            ET.SubElement(joint,"child",link=child)
            ET.SubElement(joint,"origin",xyz=f".095 {sign*.008} -.032")
            ET.SubElement(joint,"axis",xyz=f"0 {sign} 0")
            ET.SubElement(joint,"limit",lower="0",upper=".033",effort="3",velocity=".2")
    system = ET.SubElement(arm,"ros2_control",name="Z1Simulation",type="system")
    hw = ET.SubElement(system,"hardware")
    ET.SubElement(hw,"plugin").text = "mujoco_ros2_control/MujocoSystemInterface"
    for name,value in [("mujoco_model",str(scene.resolve())),("initial_keyframe","ready"),("headless","true"),("odom_free_joint_name","tee_free"),("odom_topic","/z1_course_sim/tee")]:
        ET.SubElement(hw,"param",name=name).text = value
    for name,initial in zip(names,d.ctrl):
        joint = ET.SubElement(system,"joint",name=name)
        ET.SubElement(joint,"command_interface",name="position")
        state = ET.SubElement(joint,"state_interface",name="position")
        ET.SubElement(state,"param",name="initial_value").text = str(initial)
        ET.SubElement(joint,"state_interface",name="velocity")
    description = ET.tostring(arm,encoding="unicode")
    (directory/"z1_sim.urdf").write_text(description)
    types = {"joint_state_broadcaster":"joint_state_broadcaster/JointStateBroadcaster",
             "position_controller":"position_controllers/JointGroupPositionController"}
    config = {"controller_manager":{"ros__parameters":{"update_rate":100,
             **{name:{"type":plugin} for name,plugin in types.items()}}},
             "position_controller":{"ros__parameters":{"joints":names,"type":types["position_controller"]}},
             "joint_state_broadcaster":{"ros__parameters":{"type":types["joint_state_broadcaster"]}}}
    params = directory/"controllers.yaml"
    params.write_text(yaml.safe_dump(config))
    return description, str(params)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--export",type=Path,help="write a new directory containing standalone MJCF, URDF and YAML")
    parser.add_argument("--seed",type=int,default=100)
    parser.add_argument("--gripper",choices=["parallel","unitree"],default="parallel")
    args = parser.parse_args()
    if args.export:
        args.export.mkdir(parents=True,exist_ok=False)
        export(args.export,args.seed,args.gripper)
        return
    from launch import LaunchDescription, LaunchService
    from launch.actions import Shutdown
    from launch_ros.actions import Node
    from launch_ros.parameter_descriptions import ParameterValue
    with TemporaryDirectory(prefix="z1_ros_sim_") as folder:
        description, params = export(Path(folder),args.seed,args.gripper)
        nodes = [Node(package="robot_state_publisher",executable="robot_state_publisher",
                      parameters=[{"robot_description":ParameterValue(description,value_type=str)}]),
                 Node(package="mujoco_ros2_control",executable="ros2_control_node",parameters=[params],
                      remappings=[("~/robot_description","/robot_description")],on_exit=Shutdown())]
        for name in ("joint_state_broadcaster","position_controller"):
            nodes.append(Node(package="controller_manager",executable="spawner",
                              arguments=[name,"--param-file",params]))
        launch = LaunchService()
        launch.include_launch_description(LaunchDescription(nodes))
        return launch.run()


if __name__ == "__main__":
    sys.exit(main())
