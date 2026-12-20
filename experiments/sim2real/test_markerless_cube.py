"""Measured OpenMV frames and numeric checks. No SDK, physics or live camera."""
import json
from itertools import islice
from pathlib import Path
import unittest
from unittest.mock import patch

import cv2
import numpy as np

from benchmark_cube_tracking import replay, summarize
from parcel_scene import RealParcelTracker
from pick_evidence import CubeEvidence, unique_cube
from twin.cube_view import VISIBLE, candidates, measure_vertices
from twin.rig import LAYOUT
from twin.tabletop import Tabletop, _intensity, _possible_match, _score
from twin.track_camera import OutlineOnly, target
from vision_chat import FrameRate


class Timing(unittest.TestCase):
    def test_camera_count_is_independent_of_window_refresh(self):
        sensor,ui = FrameRate(),FrameRate()
        for i in range(48):
            camera = sensor.sample(i*.125)
            if i%8==0:
                shown = ui.sample(i*.125)
        self.assertEqual((camera["count"],camera["fps"],camera["max_gap_ms"]),(48,8.,125.))
        self.assertEqual((shown["count"],shown["fps"],shown["gap_ms"]),(6,1.,1000.))

LOGS = Path(__file__).resolve().parent/"logs"
MPC = LOGS/"real-20261220-120217-1797739454968036416.frames"
ARM = LOGS/"explicit/live-20261217/raw"


def read(path):
    return cv2.cvtColor(cv2.imread(str(path)),cv2.COLOR_BGR2RGB)


class ParcelScreen(unittest.TestCase):
    def test_screen_keeps_rgb_match_including_weak_intensity_contrast(self):
        rng = np.random.default_rng(291)
        for chroma in (False,True):
            crop = rng.integers(0,256,size=(110,125,3),dtype=np.uint8)
            p = rng.integers(15,241,size=(28,35,3),dtype=np.uint8)
            if chroma:
                p[:,:,1] = 255-p[:,:,0]
                p[:,:,2] = 129
            crop[15:43,27:62] = p
            self.assertGreater(_score(crop,p).max(),.99)
            self.assertTrue(_possible_match(_intensity(crop),p))

    def test_rejects_unrelated_grey_before_rgb(self):
        rng = np.random.default_rng(359)
        crop = rng.integers(0,256,size=(110,125,1),dtype=np.uint8).repeat(3,axis=2)
        p = rng.integers(0,256,size=(28,35,1),dtype=np.uint8).repeat(3,axis=2)
        self.assertFalse(_possible_match(_intensity(crop),p))
        self.assertLess(_score(crop,p).max(),.74)


@unittest.skipUnless((MPC/"000019.png").is_file(),"requires December OpenMV recordings")
class MarkerlessCube(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cv2.setNumThreads(1)
        cls.rgb = read(MPC/"000002.png")
        (_,cls.hull), = candidates(cls.rgb,separate=True)

    def test_failure_window_full_pipeline_with_original_feedback(self):
        trace = list(islice(replay(MPC),21))
        self.assertEqual([r["ref"] for r in trace[:2]],["waiting_for_stable_landmarks"]*2)
        self.assertEqual(summarize(trace)["measured"]["frames"],19)
        self.assertEqual({r["id"] for r in trace[2:]},{"cube-1"})
        for r in trace[16:20]:
            self.assertTrue(r["paired_hover"])
            self.assertEqual(r["stage"],"six_vertices")
            self.assertLessEqual(r["rms_px"],3.5)

    def test_current_edges_required_even_with_good_flow(self):
        uv,source = measure_vertices(self.rgb,self.hull)
        self.assertEqual(source,"support_edges")
        self.assertTrue(np.all(uv[VISIBLE]>0))
        np.testing.assert_array_equal(uv[3],[-1,-1])
        with patch("twin.cube_view._flow_seed",return_value=uv):
            measured,_ = measure_vertices(np.zeros_like(self.rgb),self.hull,(self.rgb,uv))
            self.assertIsNone(measured)
            occluded = self.rgb.copy()
            occluded[:,232:] = 120
            measured,_ = measure_vertices(occluded,self.hull,(self.rgb,uv))
            self.assertIsNone(measured)

    def test_displaced_pixels_keep_id_without_moving_holes_or_reusing_lost_cube(self):
        tracker = RealParcelTracker(LAYOUT,grid_only=True)
        origin = None
        # Numerical image-coordinate stimulus, not a physical speed estimate.
        for i,dx in enumerate((0,0,0,0,24,48,72,48,24,0,None)):
            frame = np.full_like(self.rgb,110)
            frame[280:,350:] = self.rgb[280:,350:]
            if dx is not None:
                dy = dx//3
                frame[343+dy:421+dy,179+dx:253+dx] = self.rgb[343:421,179:253]
            scene = tracker.update(frame,.125*i)
            if i<2 or dx is None:
                with self.assertRaises(ValueError):
                    unique_cube(scene)
                continue
            self.assertEqual(unique_cube(scene)["id"],"cube-1")
            center = np.mean(scene["cube_view"]["vertices_px"],axis=0)
            if origin is None:
                origin = center
            self.assertLess(np.linalg.norm(center-origin-[dx,dy]),.6)

    def test_flow_only_after_adjacent_accepted_frame(self):
        table = Tabletop(None,grid_only=True)
        for t in (0.,.12,.24,.36):
            frame = table.update(self.rgb,t)
        self.assertEqual(frame["observations"]["I1"]["edge_source"],"lk_edges")
        with patch("twin.cube_view._flow_seed",side_effect=AssertionError("stale seed")):
            delayed = table.update(self.rgb,.75)
        self.assertEqual(delayed["observations"]["I1"]["edge_source"],"support_edges")

    def test_merged_carton_is_separated_on_both_recordings(self):
        for name,index in (("174909",18),("175546",73)):
            folder = next(LOGS.glob(f"real-20261219-{name}-*.frames"))
            rgb = read(folder/f"{index:06d}.png")
            (box,hull), = candidates(rgb,separate=True)
            self.assertGreater(box[0],180)
            self.assertIsNotNone(measure_vertices(rgb,hull)[0])

    @unittest.skipUnless((ARM/"0030.png").is_file(),"requires recorded occlusion")
    def test_sleeve_and_background_cannot_replace_cube(self):
        for i in (29,30,40):
            rgb = read(ARM/f"{i:04d}.png")
            self.assertEqual(list(candidates(rgb,separate=True)),[])

    def test_outline_has_no_object_pnp_or_authority(self):
        tracker = OutlineOnly()
        with patch("twin.tabletop.cuboid_pose",side_effect=AssertionError("object PnP")):
            for t in (0.,.12,.24):
                frame = tracker.update(self.rgb,t)
        self.assertTrue(target(frame)["display_only"])
        self.assertFalse(target(frame)["control_valid"])
        self.assertFalse(frame["objects"])
        with self.assertRaises(ValueError):
            unique_cube(frame)
        json.dumps(frame,allow_nan=False)

    def test_distinct_observation_diagnostics(self):
        v = dict(boxes=[[1,1,50,50]],corner_status="weak_edges")
        s = dict(fixed_reference=True,timestamp_monotonic=1.,reference_reason="optical_table_pnp",
                 cube_view=v,objects=[])
        e = CubeEvidence({},s,None)
        self.assertFalse(e.observe(s,self.rgb,1.1,"hover"))
        self.assertIn("边缘",e.missing)
        self.assertFalse(e.observe(s,self.rgb,1.6,"hover"))
        self.assertIn("时间戳",e.missing)
        s["fixed_reference"] = False
        self.assertFalse(e.observe(s,self.rgb,1.7,"hover"))
        self.assertIn("孔阵",e.missing)
