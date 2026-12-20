"""Fixed-reference, measurement-only checks. No camera, control socket or physics."""
import json
from pathlib import Path
import unittest
from unittest.mock import patch

import cv2
import numpy as np

from parcel_scene import RealParcelTracker
from pick_evidence import unique_cube
from twin.rig import LAYOUT
from twin.tabletop import Tabletop
from twin.track_camera import target


DIR = Path(__file__).parent/"logs/explicit/live-20261218"
DATA = DIR/"grid-only/openmv"


def load(directory, index):
    return cv2.cvtColor(cv2.imread(str(directory/f"{index:04d}.png")),cv2.COLOR_BGR2RGB)


@unittest.skipUnless((DATA/"0000.png").is_file(), "requires recorded OpenMV images")
class GridTracking(unittest.TestCase):
    def setUp(self):
        cv2.setNumThreads(1)
        self.rgb = load(DATA,7)
        self.tracker = RealParcelTracker(LAYOUT)
        self.t = 0.

    def observe(self, image, n=1):
        for _ in range(n):
            self.t += .125
            scene = self.tracker.update(image,self.t)
        return scene

    def test_board_height_and_edge_pixels_have_no_role(self):
        # Even the pose initializer cannot read a mat or articulated-arm landmark.
        config = json.loads(LAYOUT.read_text())
        for key in ("board_pixels","board_near_y_m","operation_surface_z_m","operation_surface_size_m",
                    "camera_position_m","camera_yaw_deg","camera_pitch_deg"):
            del config[key]
        from twin.rig import read
        def settings(path):
            if path==LAYOUT:
                return config
            ref = read(path)
            for key in ("edges","shoulder_uv","shoulder_angles_deg","fixture_rois",
                        "grid_origin_prior_mm","grid_origin_sigma_mm"):
                del ref[key]
            return ref
        with patch("twin.tabletop.read",side_effect=settings), \
             patch("twin.tabletop.find_edges",side_effect=AssertionError("mat queried")):
            free = Tabletop(object(),grid_only=True)
            for i in range(3):
                frame = free.update(self.rgb,i*.125)
        scene = self.observe(self.rgb,3)
        item = target(scene)
        self.assertEqual(item["geometry"],"grid_base_pnp")
        self.assertEqual(item["size_source"],"nominal_model")
        self.assertEqual(unique_cube(scene),item)
        self.assertNotIn("pnp_vs_surface_mm",scene["cube_view"])
        self.assertFalse(item["control_valid"])
        self.assertEqual(frame["edges"],{})
        np.testing.assert_allclose(frame["objects"][0]["center_m"],item["center_m"],atol=1.e-8)
        self.assertEqual(scene["reference_pitch_mm"],25.4)
        self.assertGreaterEqual(scene["reference_holes"],6)
        json.dumps(scene,allow_nan=False)

    def test_moving_silhouette_does_not_move_the_camera(self):
        # Deterministic image-space translations, not a claim of robot accuracy.
        def sample(x):
            frame = np.full_like(self.rgb,100)
            frame[280:,360:] = self.rgb[280:,360:]
            cutout = self.rgb[347:423,190:262].copy()
            r,g,b = cutout.astype(int).transpose(2,0,1)
            cutout[(b>r+10)&(b>g+2)] = 100
            frame[347:423,x:x+72] = cutout
            return frame
        initial = self.observe(sample(190),3)
        fixed = self.tracker.table.camera.T_base_camera.copy()
        cube = target(initial)
        for x in range(186,133,-4):
            scene = self.observe(sample(x))
            tracked = target(scene)
            self.assertEqual(tracked["id"],cube["id"])
            np.testing.assert_allclose(self.tracker.table.camera.T_base_camera,fixed,atol=1.e-9)
        self.assertGreater(np.linalg.norm(np.subtract(tracked["center_m"],cube["center_m"])),.045)
        # Deliberately jump beyond the local ROI. No old identity at the new location.
        changed = sample(270)
        jumped = self.observe(changed)
        self.assertFalse(jumped["objects"])
        self.assertTrue(target(jumped)["display_only"])
        reacquired = target(self.observe(changed,12))
        self.assertNotEqual(reacquired["id"],cube["id"])
        self.assertEqual(reacquired["geometry"],"grid_base_pnp")

    def test_ambiguous_cube_or_lost_fixture_has_no_current_position(self):
        self.assertIsNotNone(target(self.observe(self.rgb,3)))
        multiple = self.rgb.copy()
        multiple[347:423,60:132] = self.rgb[347:423,190:262]
        scene = self.observe(multiple)
        self.assertIsNone(target(scene))
        with self.assertRaises(ValueError):
            unique_cube(scene)
        hidden = self.rgb.copy()
        hidden[395:,330:] = 90
        scene = self.observe(hidden)
        self.assertFalse(scene["fixed_reference"])
        self.assertTrue(scene["cube_view"]["boxes"])
        self.assertIsNone(target(scene))
        self.assertFalse(scene["objects"])

    def test_short_landmark_recheck_publishes_no_stale_pose(self):
        first = target(self.observe(self.rgb,3))
        alignment = self.tracker.table.alignment
        waiting = (None,dict(reason="waiting_for_stable_landmarks",accepted=False))
        with patch.object(alignment,"estimate",return_value=waiting):
            self.assertEqual(self.observe(self.rgb,2)["objects"],[])
        self.assertEqual(first["id"],target(self.observe(self.rgb))["id"])
        with patch.object(alignment,"estimate",return_value=waiting):
            self.assertEqual(self.observe(self.rgb,7)["objects"],[])
        self.assertNotEqual(first["id"],target(self.observe(self.rgb,4))["id"])

    def test_partial_mount_and_tilted_cube_screenshot(self):
        # A cropped observer screenshot, including a thin annotation at the ROI.
        path = DATA.parent/"capture-01.png"
        if not path.exists():
            self.skipTest("requires recorded OpenMV tracking window")
        shot = cv2.cvtColor(cv2.imread(str(path)),cv2.COLOR_BGR2RGB)[40:520]
        scene = self.observe(shot,3)
        self.assertEqual(scene["reference_reason"],"partial_mount_pnp")
        self.assertGreaterEqual(scene["reference_holes"],10)
        item = target(scene)
        self.assertEqual(item["geometry"],"silhouette_tilted")
        self.assertTrue(item["display_only"])
        self.assertFalse(item["control_valid"])
        with self.assertRaises(ValueError):
            unique_cube(scene)

    def test_front_view_reports_outline_only(self):
        scene = self.observe(load(DIR/"cube-visibility/before",3),4)
        estimate = target(scene)
        self.assertEqual(estimate["geometry"],"silhouette_free_depth")
        self.assertTrue(estimate["display_only"])
        self.assertFalse(estimate["control_valid"])
        self.assertFalse(scene["objects"])
        with self.assertRaises(ValueError):
            unique_cube(scene)
