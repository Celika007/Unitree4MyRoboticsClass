"""Regressions for language-to-motor interlocks and the real packet path."""
import time
import unittest
from unittest.mock import patch

import numpy as np

import protections

from chat_control import MotionSession, PathCheck, action_target, local_command
from link import JOINTCTRL, Link
from scene import build


class TestLanguageControl(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model = build()
        cls.limits = cls.model.actuator_ctrlrange

    def setUp(self):
        for name in ("ENFORCE_COLLISION_AND_LIMITS","ENFORCE_STALL_STOP"):
            patcher = patch.object(protections,name,True)
            patcher.start()
            self.addCleanup(patcher.stop)
        self.q = np.deg2rad([-3.6, -.23, .47, -7.3, -1.7, .06, .56])
        self.link = Link(self.limits.copy(), demo=True)
        self.link.update(self.q, JOINTCTRL, time.monotonic())
        self.link.snapshot()
        self.motion = MotionSession(self.link, self.model)

    def test_unmentioned_axes_preserve_boundary_encoders(self):
        target = action_target({"delta_deg": [2,0,0,0,0,0,0]}, self.q, self.limits, "J1正向转2度")
        np.testing.assert_array_equal(target[1:], self.q[1:])
        self.motion.propose(target, self.q, time.monotonic(), 0.)
        self.motion.apply(0.)
        np.testing.assert_array_equal(self.link.goal[1:], self.q[1:])
        self.assertIsNotNone(self.link.update(self.q, JOINTCTRL, time.monotonic()))
        np.testing.assert_array_equal(self.link.reference[1:], self.q[1:])

    def test_questions_negations_and_nonfinite_never_execute(self):
        for phrase in ("不要让J1转2度", "如果J1转2度会怎样", "J1可以转2度吗？"):
            with self.assertRaises(ValueError):
                action_target({"delta_deg": [2,0,0,0,0,0,0]}, self.q, self.limits, phrase)
        for values in ([float("nan")]*7, [True]*7, [1]*6):
            with self.assertRaises(ValueError):
                action_target({"delta_deg": values}, self.q, self.limits, "J1转2度")
        self.assertIsNone(self.link.goal)

    def test_absolute_targets_and_outward_boundary_rejected(self):
        relative = action_target({"delta_deg": [2,0,0,0,0,0,0], "target_deg": [None]*7},
                                 self.q, self.limits, "J1正向转2度")
        self.assertAlmostEqual(relative[0]-self.q[0], np.deg2rad(2))
        target = action_target({"target_deg": [0,None,None,None,None,None,None], "delta_deg": [0]*7},
                               self.q, self.limits, "J1回零")
        self.assertEqual(target[0], 0.)
        np.testing.assert_array_equal(target[1:], self.q[1:])
        for delta in ([0,-1,0,0,0,0,0], [400,0,0,0,0,0,0]):
            with self.assertRaises(ValueError):
                action_target({"delta_deg": delta}, self.q, self.limits, "转动")

    def test_cancel_stale_camera_and_changed_feedback(self):
        target = self.q.copy(); target[0] += .03
        self.motion.propose(target, self.q, time.monotonic(), 0.)
        self.motion.hold()
        with self.assertRaises(ValueError):
            self.motion.apply(0.)
        self.motion.propose(target, self.q, time.monotonic(), 0.)
        with self.assertRaises(ValueError):
            self.motion.apply(2.)
        self.assertIsNone(self.link.goal)
        with self.assertRaises(ValueError):
            self.motion.propose(target, self.q, time.monotonic()-31, 0.)
        self.link.update(self.q+.025, JOINTCTRL, time.monotonic())
        with self.assertRaises(ValueError):
            self.motion.propose(target, self.q, time.monotonic(), 0.)

    def test_camera_loss_during_motion_holds_and_no_false_completion(self):
        target = self.q.copy(); target[0] += .03
        self.motion.propose(target, self.q, time.monotonic(), 0.)
        self.motion.apply(0.)
        self.assertIsNone(self.motion.poll(0.))
        result = self.motion.poll(2.)
        self.assertIn("未确认完成", result)
        np.testing.assert_array_equal(self.link.goal, self.q)
        self.assertIsNone(self.motion.active)

    def test_mujoco_path_and_stop_without_model(self):
        target = self.q.copy(); target[0] += np.deg2rad(2)
        result = PathCheck(self.model).check(self.q, target)
        self.assertGreater(result["samples"], 2)
        for phrase in ("停止", "请停止运动！", "停下", "/hold", "保持当前位置"):
            self.assertEqual(local_command(phrase), "/hold")
        self.assertIsNone(local_command("你看到了什么"))

    def test_absolute_relative_confusion_and_wrong_numbers_rejected(self):
        with self.assertRaisesRegex(ValueError, "语义校验"):
            action_target({"delta_deg": [-3.6,0,0,0,0,0,0]}, self.q, self.limits,
                          "请把J1转到-3.6度，其他关节保持不动。")
        with self.assertRaisesRegex(ValueError, "语义校验"):
            action_target({"delta_deg": [3,0,0,0,0,0,0]}, self.q, self.limits,
                          "第一关节正向转两度")
        target = action_target({"delta_deg": [-2,0,0,0,0,0,0]}, self.q, self.limits,
                               "第一关节负方向转动两度")
        self.assertAlmostEqual(target[0]-self.q[0], np.deg2rad(-2))


if __name__ == "__main__":
    unittest.main()
