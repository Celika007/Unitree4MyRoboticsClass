"""Kinematic display of the manufacturer's Z1 joint frames and link meshes."""
from pathlib import Path
import sys
import xml.etree.ElementTree as ET

import mujoco as mj

EXPERIMENTS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(EXPERIMENTS / "contact"))
from unitree_tool import attach_gripper

DESCRIPTION = EXPERIMENTS.parent / "开发工具/unitree_ros-master/robots/z1_description"
NAMES = [f"joint{i}" for i in range(1, 7)] + ["jointGripper"]


def build(*, cup=False, lab_layout=None, hardware_guard=False):
    root = description(cup=cup, lab_layout=lab_layout, hardware_guard=hardware_guard)
    return mj.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))


def description(*, cup=False, lab_layout=None, hardware_guard=False):
    """Share the actual Z1 transforms, meshes and measured tables with contact rollouts."""
    # A hardware viewer without an explicit layout must still use the finite
    # lab surfaces. The origin of the base frame is not a physical floor.
    if hardware_guard and lab_layout is None:
        lab_layout = Path(__file__).with_name("lab_layout.json")
    arm = ET.parse(DESCRIPTION / "xacro/z1.urdf").getroot()
    root = ET.fromstring("""<mujoco model="Z1 joint display">
      <compiler angle="radian" eulerseq="XYZ"/>
      <visual><headlight ambient=".5 .5 .5"/><map znear=".01"/></visual>
      <asset/><worldbody><light pos=".1 -.6 1.4"/>
      <geom type="plane" size="1 1 .02" rgba=".18 .22 .25 1"/></worldbody>
    </mujoco>""")
    parent = root.find("worldbody")
    if cup:
        body = ET.SubElement(parent, "body", name="thermos", mocap="true", pos=".42 0 .07")
        ET.SubElement(body, "geom", name="thermos_shell", type="cylinder",
                      size=".03 .07", rgba=".14 .49 .31 0", contype="0", conaffinity="0")
    asset = root.find("asset")
    for i, name in enumerate(["base_static_joint", *NAMES[:6]]):
        joint = arm.find(f"joint[@name='{name}']")
        origin = joint.find("origin")
        link = joint.find("child").get("link")
        parent = ET.SubElement(parent, "body", name=link, pos=origin.get("xyz"),
                               euler=origin.get("rpy"))
        if i:
            limit = joint.find("limit")
            ET.SubElement(parent, "joint", name=name, axis=joint.find("axis").get("xyz"),
                          range=f"{limit.get('lower')} {limit.get('upper')}")
        mesh = DESCRIPTION / f"meshes/collision/z1_Link{i:02}.STL"
        ET.SubElement(asset, "mesh", name=link, file=str(mesh))
        color = ".73 .78 .83 1" if i % 2 == 0 else ".31 .40 .50 1"
        ET.SubElement(parent, "geom", type="mesh", mesh=link, rgba=color)
    attach_gripper(root, parent, DESCRIPTION)
    actuators = ET.SubElement(root, "actuator")
    for name in NAMES:
        joint = root.find(f".//joint[@name='{name}']")
        ET.SubElement(actuators, "position", name=name, joint=name,
                      ctrlrange=joint.get("range"), ctrllimited="true")
    if lab_layout is not None:
        if __package__:
            from .lab_layout import add_layout
        else:
            from lab_layout import add_layout
        add_layout(root, lab_layout)
    return root

