"""Common physical Z1 model for offline experiments. No language or SDK dependency."""
from pathlib import Path
import xml.etree.ElementTree as ET

import mujoco as mj
import numpy as np

if __package__:
    from .scene import DESCRIPTION, description
    from .lab_layout import vector
else:
    from scene import DESCRIPTION, description
    from lab_layout import vector


LAYOUT = Path(__file__).with_name("lab_layout.json")
STEP = .002
ASSUMED_MASS = {"yellow_cube": .060, "cardboard_box": .120}


def contact_model(objects, layout=LAYOUT, *, friction=1.0, mass_scale=1., decorate=None):
    """Import the same finite tables and vendor jaw meshes, adding free rigid bodies."""
    root = description(lab_layout=layout)
    # The fixed link00 is welded to world. Its bearing touches link01 at J1.
    # Exclude just this parent-child pair, like the other articulated joints.
    ET.SubElement(ET.SubElement(root, "contact"), "exclude", body1="link00", body2="link01")
    ET.SubElement(root, "option", timestep=str(STEP), integrator="implicitfast",
                  cone="elliptic", impratio="10")
    urdf = ET.parse(DESCRIPTION/"xacro/z1.urdf").getroot()
    for i, actuator in enumerate(root.find("actuator")):
        if i == 6:
            actuator.attrib.update(kp="18", kv="1.3", forcerange="-4 4")
            continue
        name = f"link{i+1:02}"
        body = root.find(f".//body[@name='{name}']")
        source = urdf.find(f"link[@name='{name}']/inertial")
        inertia = source.find("inertia")
        ET.SubElement(body, "inertial", mass=source.find("mass").get("value"),
                      pos=source.find("origin").get("xyz"),
                      fullinertia=" ".join(inertia.get(key) for key in
                                           ("ixx","iyy","izz","ixy","ixz","iyz")))
        body.find("joint").set("armature", ".015")
        limit = 60 if i == 1 else 30
        actuator.attrib.update(kp="210", kv="12", forcerange=f"-{limit} {limit}")
    world = root.find("worldbody")
    for obj in objects:
        kind = obj["candidate"]
        yaw = np.deg2rad(obj["yaw_deg"])
        body = ET.SubElement(world, "body", name=obj["id"], pos=vector(obj["center_m"]),
                             quat=vector([np.cos(yaw/2),0,0,np.sin(yaw/2)]))
        ET.SubElement(body, "freejoint", name=obj["id"]+"_pose")
        ET.SubElement(body, "geom", name=obj["id"], type="box",
                      size=vector(np.asarray(obj["size_m"])/2),
                      rgba="1 .83 .04 1" if kind == "yellow_cube" else ".74 .45 .19 1",
                      friction=f"{friction} .006 .001", mass=str((obj.get("mass_kg") or ASSUMED_MASS[kind])*mass_scale))
    if decorate is not None:
        decorate(root)
    return mj.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))


def jaw_contacts(m, d, obj_id):
    gid = m.geom(obj_id).id
    return {m.geom(int(j if i == gid else i)).name.split("_")[0]
            for i, j in d.contact.geom if gid in (i,j)}
