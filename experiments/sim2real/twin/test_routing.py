"""Controller-scheme selection and bounded parameter execution."""
from importlib.util import find_spec
import os
import unittest

import cv2

from .language import Decision
from .params import resolve, validate_params


class ParameterResolutionTests(unittest.TestCase):
    def test_defaults_and_auto_horizon(self):
        auto = resolve("auto", {})
        self.assertEqual(auto["name"], "mpc")
        self.assertEqual(auto["horizon"], 12)
        self.assertEqual(auto["control_hz"], 20)
        self.assertAlmostEqual(auto["step"], .05)
        high = resolve("mpc", {"control_hz": 30})
        self.assertEqual(high["control_hz"], 30)
        self.assertGreaterEqual(high["horizon"]/high["control_hz"], .6)
        self.assertAlmostEqual(high["step"], 1/30)
        sampled = resolve("mppi", {"samples": 128, "temperature": .8})
        self.assertEqual(sampled["name"], "mppi")
        self.assertEqual(sampled["samples"], 128)
        self.assertEqual(sampled["horizon"], 10)
        self.assertEqual(sampled["temperature"], .8)

    def test_invalid_combinations_are_rejected(self):
        for controller, params in (
                ("mpc", {"horizon": 8, "control_hz": 20}),
                ("mpc", {"horizon": 12, "control_hz": 40}),
                ("mppi", {"horizon": 4, "control_hz": 40}),
                ("mpc", {"samples": 64}),
                ("auto", {"temperature": .5})):
            with self.subTest(controller=controller, params=params), self.assertRaises(ValueError):
                validate_params(controller, params)
        with self.assertRaises(ValueError):
            Decision("above", "I1", controller="mppi", params={"horizon": 24})


@unittest.skipUnless(find_spec("osqp") and hasattr(getattr(cv2, "aruco", None), "ArucoDetector")
                     and (os.getenv("MUJOCO_GL") in ("egl", "osmesa") or os.getenv("DISPLAY")),
                     "用 ./qwen_twin.sh --check 运行带渲染的闭环测试")
class RoutingSimulationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.threads = cv2.getNumThreads()
        cv2.setNumThreads(1)

    @classmethod
    def tearDownClass(cls):
        cv2.setNumThreads(cls.threads)

    def run_case(self, name, decision):
        from .benchmark import run_one
        return run_one("test_routing_"+name, decision, record=False)

    def test_mpc_selected_with_requested_horizon(self):
        decision = Decision("above", "I1", controller="mpc",
                            params={"horizon": 16, "control_hz": 20})
        result = self.run_case("mpc", decision)
        self.assertEqual(result["status"], "completed")
        self.assertTrue(result["physical_success"])
        self.assertEqual(result["controller"], "mpc")
        self.assertEqual(result["controller_config"]["horizon"], 16)
        self.assertEqual(result["controller_config"]["control_hz"], 20)
        self.assertLess(result["hover_error_mm"], 5.)

    def test_mppi_selected_for_fast_noncontact_hover(self):
        decision = Decision("above", "I1", controller="mppi",
                            params={"horizon": 10, "samples": 64, "control_hz": 20})
        result = self.run_case("mppi", decision)
        self.assertEqual(result["status"], "completed")
        self.assertTrue(result["physical_success"])
        self.assertEqual(result["controller"], "mppi")
        self.assertEqual(result["controller_config"]["samples"], 64)
        self.assertEqual(result["controller_config"]["horizon"], 10)
        self.assertLess(result["hover_error_mm"], 5.)
        self.assertEqual(result["bilateral_samples"], 0)

    def test_mppi_tracks_moving_target(self):
        from .benchmark import run_one
        decision = Decision("above", "I1", controller="mppi")
        result = run_one("test_routing_moving_mppi", decision, moving=True, record=False)
        self.assertEqual(result["status"], "completed")
        self.assertTrue(result["physical_success"])
        self.assertEqual(result["controller"], "mppi")
        self.assertTrue(result["moving_fixture"])
        self.assertLess(result["hover_error_mm"], 5.)
        self.assertEqual(result["bilateral_samples"], 0)
