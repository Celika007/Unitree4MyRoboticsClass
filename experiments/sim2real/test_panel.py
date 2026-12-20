"""Native MuJoCo control mapping and hardware protocol regressions."""
import struct
import time
import unittest
from unittest.mock import patch

import glfw
import numpy as np

import protections
from link import HEADER, JOINTCTRL, JOINT_STATE, Link, RATE, read_state
from scene import NAMES
from viewer import JointBridge


class TestBridge(unittest.TestCase):
    def setUp(self):
        for name in ("ENFORCE_COLLISION_AND_LIMITS","ENFORCE_STALL_STOP"):
            patcher = patch.object(protections,name,True)
            patcher.start()
            self.addCleanup(patcher.stop)

    def test_missing_first_frame_is_explicit_and_late_frame_initializes_all_axes(self):
        bridge = JointBridge()
        bridge.link = Link(bridge.model.actuator_ctrlrange.copy(), demo=True)
        self.assertFalse(bridge.wait_for_feedback(.02))
        q = np.array([.1,.7,-1.,.2,.1,-.1,-.8])
        bridge.link.update(q, JOINTCTRL, time.monotonic())
        self.assertTrue(bridge.wait_for_feedback())
        np.testing.assert_array_equal(bridge.data.qpos, q)
        self.assertIsNone(bridge.link.goal)
        # A new session must not reuse the former session's target or zero pose.
        bridge.link.invalidate("disconnect")
        bridge.update()
        np.testing.assert_array_equal(bridge.data.qpos, q)
        q[6] = -.2
        bridge.link.update(q, JOINTCTRL, time.monotonic())
        bridge.update()
        np.testing.assert_array_equal(bridge.data.qpos, q)

    def test_first_frame_gripper_uses_encoder_even_above_target_limit(self):
        bridge = JointBridge()
        link = Link(bridge.model.actuator_ctrlrange.copy(), demo=True)
        bridge.link = link
        q = np.zeros(7)
        q[6] = np.deg2rad(1.43)
        link.update(q, JOINTCTRL, time.monotonic())
        bridge.wait_for_feedback()
        self.assertTrue(bridge.mirror)
        self.assertEqual(bridge.data.qpos[6], q[6])
        self.assertEqual(bridge.data.ctrl[6], 0.)
        self.assertIsNone(link.goal)
        q[6] = -.7
        link.update(q, JOINTCTRL, time.monotonic())
        bridge.update()
        self.assertEqual(bridge.data.qpos[6], -.7)

    def test_native_controls_and_encoder_mirror(self):
        bridge = JointBridge()
        model, data = bridge.model, bridge.data
        for i, name in enumerate(NAMES):
            self.assertEqual(model.actuator(name).id, i)
            self.assertEqual(model.joint(name).qposadr[0], i)
            np.testing.assert_allclose(model.actuator_ctrlrange[i], model.joint(name).range)
        link = Link(model.actuator_ctrlrange.copy(), demo=True)
        bridge.link = link
        q = data.qpos.copy()
        link.update(q, JOINTCTRL, time.monotonic())
        bridge.update()
        data.ctrl[0] += .05
        bridge.update([glfw.KEY_M])
        self.assertAlmostEqual(data.qpos[0], .05)
        self.assertIsNone(link.goal)
        bridge.update([glfw.KEY_ENTER])
        self.assertAlmostEqual(link.goal[0], .05)
        self.assertAlmostEqual(data.qpos[0], 0.)
        q[0] = .02
        link.update(q, JOINTCTRL, time.monotonic())
        bridge.update()
        self.assertAlmostEqual(data.qpos[0], .02)
        bridge.update([glfw.KEY_H])
        self.assertAlmostEqual(link.goal[0], .02)

    def test_zero_preview_and_rejected_j3_feedback(self):
        bridge = JointBridge()
        np.testing.assert_array_equal(bridge.data.qpos, np.zeros(7))
        np.testing.assert_array_equal(bridge.data.ctrl, np.zeros(7))
        link = Link(bridge.model.actuator_ctrlrange.copy(), demo=True)
        bridge.link = link
        q = np.zeros(7)
        q[2] = np.deg2rad(1.96)
        self.assertIsNone(link.update(q, 1, time.monotonic()))
        bridge.update([glfw.KEY_ENTER])
        self.assertIn("J3", bridge.status)
        np.testing.assert_allclose(bridge.data.qpos, q)
        np.testing.assert_array_equal(bridge.data.ctrl, np.zeros(7))
        with self.assertRaises(ValueError):
            link.apply(np.zeros(7))
        self.assertIsNone(link.goal)
        q[2] = -.01
        link.update(q, 1, time.monotonic())
        bridge.update([glfw.KEY_ENTER])
        np.testing.assert_array_equal(bridge.data.ctrl, q)
        self.assertIsNone(link.goal)

    def test_target_sync_at_joint2_lower_limit(self):
        bridge = JointBridge()
        link = Link(bridge.model.actuator_ctrlrange.copy(), demo=True)
        bridge.link = link
        q = np.array([-.00882, -.00176, -.0334, -.0607, -.0369, .0397, -.141])
        link.update(q, JOINTCTRL, time.monotonic())
        bridge.update()
        self.assertIsNone(link.goal)
        self.assertEqual(bridge.data.ctrl[1], 0.)
        bridge.update([glfw.KEY_ENTER])
        np.testing.assert_array_equal(link.goal, bridge.data.ctrl)
        np.testing.assert_array_equal(bridge.data.qpos, q)
        bridge.update([glfw.KEY_H])
        self.assertEqual(link.goal[1], q[1])
        self.assertEqual(bridge.data.ctrl[1], 0.)
        link.apply(q)  # Stationary tolerated encoder offsets must not move another axis.
        outward = q.copy()
        outward[1] -= .01
        with self.assertRaises(ValueError):
            link.apply(outward)

    def test_packets_and_timeout(self):
        limits = np.tile([-1.,1.],(7,1))
        link = Link(limits, demo=True)
        q = np.arange(7)*.02
        packet = struct.pack("<2si", HEADER, 1) + b"".join(
            JOINT_STATE.pack(0,0,0,v,38,0,0,39,0,0) for v in q) + bytes(48)
        measured, mode = read_state(packet)
        np.testing.assert_allclose(q, measured)
        with self.assertRaises(ValueError):
            read_state(packet[:-1])
        broken = bytearray(packet)
        broken[6+17] = 1
        with self.assertRaises(ValueError):
            read_state(broken)
        now = time.monotonic()
        self.assertIsNone(link.update(measured,mode,now))
        link.snapshot()
        link.apply(q+.3)
        np.testing.assert_allclose(link.goal, q+.3)
        np.testing.assert_allclose(link.reference, q)
        link.apply(q+.08)
        self.assertFalse(link.update(q,1,now+.01)[6])
        cmd = link.update(q,JOINTCTRL,now+.015)
        self.assertEqual(len(cmd),147)
        self.assertEqual(cmd[:7], struct.pack("<2si?",HEADER,JOINTCTRL,True))
        self.assertLess(abs(struct.unpack_from("<f",cmd,15)[0]-q[0]), RATE*.004+1e-9)
        self.assertIsNone(link.update(q,JOINTCTRL,now+.4))
        self.assertIsNone(link.goal)
        self.assertIsNone(link.update(q,JOINTCTRL,now+.41))

    def test_large_target_keeps_speed_and_tracking_checks(self):
        link = Link(np.tile([-2., 2.], (7, 1)), demo=True)
        q = np.zeros(7)
        now = time.monotonic()
        link.update(q, JOINTCTRL, now)
        link.snapshot()
        link.apply(np.ones(7))
        self.assertIsNotNone(link.update(q, JOINTCTRL, now+.004))
        self.assertLessEqual(np.max(link.reference), RATE*.004+1e-10)
        self.assertIsNone(link.update(q+.3, JOINTCTRL, now+.008))
        self.assertIsNone(link.goal)
        self.assertIn("跟踪偏差", link.status)


if __name__=="__main__":
    unittest.main()
