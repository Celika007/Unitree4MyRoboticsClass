"""Offline MuJoCo integration, gated on the optional solver and marker library."""
from importlib.util import find_spec
import os
import unittest

import cv2


@unittest.skipUnless(find_spec("osqp") and hasattr(getattr(cv2,"aruco",None),"ArucoDetector")
                     and (os.getenv("MUJOCO_GL") in ("egl","osmesa") or os.getenv("DISPLAY")),
                     "用 ./qwen_twin.sh --check 运行带渲染的闭环测试")
class SimulationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.threads = cv2.getNumThreads()
        cv2.setNumThreads(1)

    @classmethod
    def tearDownClass(cls):
        cv2.setNumThreads(cls.threads)

    def case(self, name):
        from .benchmark import CASES, run_one
        _,d,opts = next(c for c in CASES if c[0]==name)
        return run_one("test_"+name,d,record=False,**opts)

    def test_measured_contact_and_two_cycles(self):
        result = self.case("shake")
        self.assertEqual(result["status"],"completed")
        self.assertTrue(result["physical_success"])
        self.assertGreater(result["peak_rise_mm"],70)
        self.assertGreater(result["bilateral_samples"],0)
        self.assertEqual(result["bilateral_samples"],result["carried_samples"])
        self.assertEqual(len(result["peak_to_peak_mm"]),2)
        self.assertGreater(min(result["peak_to_peak_mm"]),18.)
        self.assertLessEqual(result["max_acceleration_ratio"],1.001)
        self.assertLessEqual(result["max_velocity_ratio"],1.001)

    def test_noncontact_moving_target(self):
        result = self.case("moving")
        self.assertTrue(result["physical_success"])
        self.assertLess(result["hover_error_mm"],5.)
        self.assertEqual(result["bilateral_samples"],0)
        self.assertGreater(result["local_scans"],1)

    def test_blocked_goal_does_not_start(self):
        result = self.case("blocked")
        self.assertFalse(result["physical_success"])
        self.assertIn("obstacle",result["status"])
        self.assertEqual(result["steps"],0)

    def test_reacquisition_invalidates_plan(self):
        result = self.case("long")
        self.assertEqual(result["status"],"low_visibility")
        stop = result["stop"]
        self.assertIsNotNone(stop["lost_at"])
        self.assertGreater(stop["recovered_at"],stop["lost_at"])
        self.assertTrue(stop["stale_request"])
        self.assertEqual(stop["planned_steps_after_stop"],0)
        self.assertEqual(stop["issued"],result["steps"])

    def test_unverified_grasp_is_not_lifted(self):
        result = self.case("vision_only")
        self.assertEqual(result["status"],"ask")
        self.assertFalse(result["physical_success"])
        self.assertLess(result["peak_rise_mm"],10)
