"""Joint-space return-to-original-pose checks without devices."""
import unittest

import numpy as np

from link import JOINTCTRL
from real_home import JointReturn
from twin.grasp_path import bounds


class FakeLink:
    def __init__(self, q):
        arm = bounds()
        self.limits = np.column_stack([arm, [-2.5, 2.5]]).T
        self.measured = np.asarray(q, float).copy()
        self.reference = self.measured.copy()
        self.goal = None
        self.mode = JOINTCTRL
        self.calls = []
        self.held = False

    def snapshot(self):
        return self.measured.copy(), "test"

    def apply(self, target, *, synchronized=False):
        self.goal = np.asarray(target, float).copy()
        self.reference = self.measured.copy()
        self.calls.append(("apply", self.goal.copy()))

    def retarget(self, target, *, hover_dt=None, approach_dt=None, rate=None, accel=None):
        target = np.asarray(target, float)
        assert abs(target[6]-self.goal[6]) <= 1e-6
        self.goal = target.copy()
        self.calls.append(("retarget", target.copy(), rate, accel, hover_dt))

    def hold(self):
        self.held = True
        self.goal = self.measured.copy()
        self.reference = self.measured.copy()


class JointReturnTests(unittest.TestCase):
    def test_returns_to_startup_arm_pose_and_holds_gripper(self):
        start = np.array([0., 1.45, -1.1, -.35, 0., 0., -.4])
        home = np.array([-.1, 1.2, -.8, .2, 0., 0., -.9])
        link = FakeLink(start)
        mover = JointReturn(link, rate_deg=20.)
        message = mover.start(start, home, 1.)
        self.assertTrue(mover.active)
        self.assertIn("JOINTCTRL", message)
        np.testing.assert_allclose(link.calls[0][1], start)
        mover.update(1.02)
        self.assertEqual(mover.state, "returning")
        retargets = [c for c in link.calls if c[0] == "retarget"]
        self.assertTrue(retargets)
        np.testing.assert_allclose(retargets[-1][1][:6], home[:6])
        self.assertAlmostEqual(retargets[-1][1][6], start[6])  # keep current opening
        self.assertAlmostEqual(retargets[-1][2], np.deg2rad(20.))
        link.measured = retargets[-1][1].copy()
        mover.update(1.04)
        self.assertFalse(mover.active)
        self.assertTrue(link.held)
        self.assertIn("已回到原位", mover.message)

    def test_manual_stop_requests_hold(self):
        start = np.array([0., 1.45, -1.1, -.35, 0., 0., -.4])
        home = np.array([-.1, 1.2, -.8, .2, 0., 0., -.9])
        link = FakeLink(start)
        mover = JointReturn(link)
        with self.assertRaises(ValueError):
            JointReturn(link, rate_deg=1.)
        mover.start(start, home, 1.)
        mover.update(1.02)
        mover.stop("停止跟随")
        self.assertFalse(mover.active)
        self.assertTrue(link.held)
        self.assertEqual(mover.message, "停止跟随")
