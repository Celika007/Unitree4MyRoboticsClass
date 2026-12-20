"""Import the vendor gripper collision meshes and inertials from the Z1 xacro."""
import xml.etree.ElementTree as ET
from functools import lru_cache

import numpy as np
from scipy.spatial import ConvexHull


@lru_cache(maxsize=2)
def convex_sections(path):
    """Intersect original STL triangle edges with longitudinal slab boundaries."""
    record = np.dtype([("normal","<f4",3),("vertices","<f4",(3,3)),("attribute","<u2")])
    triangles = np.fromfile(path,dtype=record,offset=84)["vertices"].astype(float)
    vertices = triangles.reshape(-1,3)
    edges = np.roll(triangles,-1,axis=1).reshape(-1,3)
    planes = np.linspace(vertices[:,0].min(),vertices[:,0].max(),11)
    cuts = []
    for x in planes:
        mask = (vertices[:,0]-x)*(edges[:,0]-x)<0
        a,b = vertices[mask],edges[mask]
        cuts.append(a+(b-a)*((x-a[:,0])/(b[:,0]-a[:,0]))[:,None])
    sections = []
    for i,(lo,hi) in enumerate(zip(planes[:-1],planes[1:])):
        middle = vertices[(vertices[:,0]>=lo)&(vertices[:,0]<=hi)]
        points = np.unique(np.vstack([middle,cuts[i],cuts[i+1]]).round(7),axis=0)
        hull = ConvexHull(points)
        sections.append(" ".join(f"{v:.7g}" for v in points[hull.vertices].ravel()))
    return sections


def attach_gripper(root, flange, description):
    xacro = ET.parse(description / "xacro/robot.xacro").getroot()
    constants = {node.get("name"): node.get("value") for node in
                 ET.parse(description / "xacro/const.xacro").getroot()}
    assets = root.find("asset")
    if assets is None:
        assets = ET.SubElement(root, "asset")

    parent = flange
    for link_name, joint_name, contact_name in (
        ("gripperStator", "gripperStator", "fixed_jaw"),
        ("gripperMover", "jointGripper", "moving_jaw"),
    ):
        link = xacro.find(f".//link[@name='{link_name}']")
        joint = xacro.find(f".//joint[@name='{joint_name}']")
        body = ET.SubElement(parent, "body", name=link_name, pos=joint.find("origin").get("xyz"))
        if joint_name == "jointGripper":
            ET.SubElement(body, "joint", name=joint_name, axis=joint.find("axis").get("xyz"),
                          range="-1.5707963267948966 0", damping=constants["jointDamping"],
                          frictionloss=constants["jointFriction"])
        basename = link.find("collision/geometry/mesh").get("filename").split("/")[-1]
        mesh_path = description / "meshes/collision" / basename
        ET.SubElement(assets, "mesh", name=link_name, file=str(mesh_path))
        ET.SubElement(body, "geom", name=link_name+"_visual", type="mesh", mesh=link_name,
                      contype="0", conaffinity="0", group="2")
        for i,vertices in enumerate(convex_sections(mesh_path)):
            part = f"{contact_name}_{i}"
            ET.SubElement(assets,"mesh",name=part,vertex=vertices)
            ET.SubElement(body,"geom",name=part,type="mesh",mesh=part,group="3",
                          friction="1.2 .005 .001",condim="4",priority="1",
                          solref=".006 1",solimp=".96 .995 .0005")
        prefix = link_name[0].upper() + link_name[1:] + "_"
        ET.SubElement(body, "inertial", mass=constants[prefix+"Mass"],
                      pos=" ".join(constants[prefix+"Com"+a] for a in "XYZ"),
                      fullinertia=" ".join(constants[prefix+k] for k in
                                           ("Ixx","Iyy","Izz","Ixy","Ixz","Iyz")))
        if joint_name == "gripperStator":
            # The site's axes specify a downward approach when commanded to identity.
            ET.SubElement(body, "site", name="tcp", pos=".132 0 .012",
                          quat=".70710678 0 -.70710678 0", size=".003")
        parent = body
