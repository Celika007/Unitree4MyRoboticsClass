"""Cross-check the measured axes, live observation lifecycle and motor isolation."""
from pathlib import Path
import unittest

import cv2
import mujoco as mj
import numpy as np

from parcel_scene import DisplayBuffer, ParcelTracker, show_parcel
from scene import build

LAYOUT = Path(__file__).with_name("lab_layout.json")


class TestParcelScene(unittest.TestCase):
    def setUp(self):
        self.tracker = ParcelTracker(LAYOUT)

    def synthetic(self, x=None):
        image = np.zeros((480,640,3),dtype=np.uint8)
        board = self.tracker.board
        cv2.fillConvexPoly(image,board.pixels.astype(np.int32),(45,90,170))
        if x is not None:
            p = board.project([x,-.11,1.05,.14,.095,.04]).round().astype(np.int32)
            cv2.fillConvexPoly(image,cv2.convexHull(p),(57,48,30))
            cv2.fillConvexPoly(image,p[4:],(160,122,44))
        return image

    def test_motion_loss_and_reacquisition(self):
        states = [self.tracker.update(self.synthetic(x),i*.1)
                  for i,x in enumerate([.40,.40,.40,.41,.42,.43,.44,.45,.45,.45])]
        self.assertFalse(states[1]["objects"])
        first, last = [state["objects"][0] for state in (states[2],states[-1])]
        self.assertEqual(first["id"],last["id"])
        self.assertAlmostEqual(last["center_m"][0]-first["center_m"][0],.05,delta=.01)
        self.assertFalse(self.tracker.update(self.synthetic(),1.)["objects"])
        for i in range(3):
            state = self.tracker.update(self.synthetic(.49),1.1+i*.1)
        self.assertEqual(state["objects"][0]["id"],last["id"])  # One missed frame keeps identity.
        self.assertFalse(self.tracker.update(self.synthetic(.49),3.)["objects"])
        self.tracker.update(self.synthetic(.49),3.1)
        self.assertNotEqual(self.tracker.update(self.synthetic(.49),3.2)["objects"][0]["id"],last["id"])

    def test_two_real_crops_and_display_only_gap(self):
        rgb = cv2.imread(str(LAYOUT.parent/"logs/board-test-v2/observed.png"))[:,:,::-1]
        for i in range(3):
            scene = self.tracker.update(rgb, i*.1)
        by_kind = {o["candidate"]:o for o in scene["objects"]}
        self.assertEqual(by_kind["yellow_cube"]["size_m"],[.05]*3)
        self.assertEqual(by_kind["cardboard_box"]["size_m"],[.11,.07,.04])
        self.assertLess(by_kind["yellow_cube"]["bbox_xywh_px"][0],
                        by_kind["cardboard_box"]["bbox_xywh_px"][0])
        display = DisplayBuffer()
        display.sample(scene,.2)
        missing = self.tracker.update(self.synthetic(),.3)
        self.assertFalse(missing["objects"])
        held = display.sample(missing,.31)["objects"]
        self.assertEqual(len(held),2)
        self.assertTrue(all(obj["held"] for obj in held))
        self.assertFalse(display.sample(missing,.53)["objects"])
        self.assertFalse(missing["objects"])

    def test_interpolation_takes_shortest_axis_rotation(self):
        display = DisplayBuffer(delay=.1)
        def frame(stamp, x, yaw):
            return {"timestamp_monotonic":stamp, "objects":[{"id":"parcel-1",
                    "candidate":"cardboard_box","center_m":[x,0,0],"yaw_deg":yaw}]}
        display.sample(frame(1.,.3,179),1.)
        current = frame(1.2,.34,1)
        middle = display.sample(current,1.2)["objects"][0]
        self.assertAlmostEqual(middle["center_m"][0],.32)
        self.assertAlmostEqual(np.sin(np.deg2rad(middle["yaw_deg"])),0.)
        self.assertEqual(current["objects"][0]["center_m"][0],.34)

    def test_layout_observation_does_not_change_robot_state(self):
        model = build(lab_layout=LAYOUT)
        data = mj.MjData(model)
        data.qpos[:] = [.05,.8,-.95,-.22,.4,0,-.32]
        mj.mj_forward(model,data)
        np.testing.assert_allclose(data.cam("openmv").xpos,[-.154,.484,.08])
        np.testing.assert_allclose(-data.cam("openmv").xmat.reshape(3,3)[:,2],
                                   [.5,-np.sqrt(.75),0],atol=1e-7)
        table = model.geom("operation_table_sketch")
        np.testing.assert_allclose(table.size[:2]*2,[.4,.4])
        self.assertAlmostEqual(table.pos[2]+table.size[2],-.09)
        q = data.qpos.copy()
        tcp = data.site("tcp").xpos.copy()
        image = cv2.imread(str(LAYOUT.parent/"logs/board-test-v1/observed.png"))
        for i in range(3):
            scene = self.tracker.update(image[:,:,::-1],i*.1)
        self.assertFalse(scene["control_valid"])
        self.assertEqual(len(scene["objects"]),1)
        show_parcel(model,data,scene)
        mj.mj_forward(model,data)
        np.testing.assert_allclose(data.geom("parcel_box").xpos,scene["objects"][0]["center_m"])
        self.assertAlmostEqual(data.geom("parcel_box").xpos[2]-model.geom("parcel_box").size[2],-.09)
        np.testing.assert_array_equal(data.qpos,q)
        np.testing.assert_allclose(data.site("tcp").xpos,tcp)
        self.assertEqual(model.geom("parcel_box").contype[0],0)
        show_parcel(model,data,None)
        self.assertEqual(model.geom("parcel_box").rgba[3],0)
