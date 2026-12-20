"""OpenMV and archived scenes only. No device or simulator initialization."""
import json
from pathlib import Path
import unittest

import cv2

from parcel_scene import DisplayBuffer, RealParcelTracker
from scene_queries import real_alignment_reply, real_contact_reply, scene_query
from twin.cube_view import candidates


HERE = Path(__file__).resolve().parent
RECORD = HERE/"logs/explicit/live-20261218/cube-visibility/before"


class CubeViewTests(unittest.TestCase):
    def test_six_measured_corners_keep_one_instance(self):
        directory = RECORD.parent/"paired-corners"
        samples = json.loads((directory/"frames.json").read_text())["rows"]
        tracker = RealParcelTracker(HERE/"lab_layout.json", {r["t"]:r for r in samples}.get,grid_only=False)
        seen = []
        for row in samples:
            rgb = cv2.imread(str(directory/row["file"]))[:,:,::-1].copy()
            scene = tracker.update(rgb, row["t"])
            if not scene["fixed_reference"]:
                self.assertFalse(scene["objects"])
                continue
            view = scene["cube_view"]
            self.assertEqual(view["corner_status"], "six_vertices")
            self.assertEqual(view["points"], 6)
            self.assertLessEqual(view["rms_pnp_px"], 3.5)
            self.assertLessEqual(view["rms_supported_px"], 5.)
            self.assertIsNone(view["proxy"])
            cube, = (o for o in scene["objects"] if o["candidate"]=="yellow_cube")
            self.assertFalse(cube["control_valid"])
            seen.append(cube["id"])
        self.assertEqual(seen, ["cube-1"]*14)
        cube.update(semantic_match=True, qwen_crop="yellow_cube")
        plan = dict(skill="align",object="cube-1",cm=8,path=["approach","above"])
        _, trace = real_alignment_reply("夹爪指向黄色方块",scene,plan,None,{})
        self.assertAlmostEqual(trace["target_m"][2], .04)
        self.assertTrue(trace["endpoint"]["reachable"])
        self.assertFalse(trace["control_valid"])

    def test_frontal_cube_without_registered_pose(self):
        tracker = RealParcelTracker(HERE/"lab_layout.json",grid_only=False)
        display = DisplayBuffer()
        for r in json.loads((RECORD/"frames.json").read_text())["rows"][:6]:
            rgb = cv2.imread(str(RECORD/r["file"]))[:,:,::-1].copy()
            scene = tracker.update(rgb, r["t"])
            view = scene["cube_view"]
            self.assertEqual(len(view["boxes"]), 1)
            self.assertLessEqual(abs(view["boxes"][0][0]-258), 3)
            rendered = display.sample(scene, r["t"])
            if not scene["fixed_reference"]:
                self.assertIsNone(view["proxy"])
                self.assertFalse(rendered["objects"])
        self.assertTrue(view["proxy"]["display_only"])
        self.assertFalse(view["proxy"]["control_valid"])
        self.assertTrue(any(o["candidate"]=="yellow_cube" for o in rendered["objects"]))
        self.assertFalse(any(o["candidate"]=="yellow_cube" for o in scene["objects"]))
        view["qwen_crop"] = "yellow_cube"
        reply, focus, _, _ = scene_query("黄色方块在哪", {"scene_estimate": scene})
        self.assertIn("仅供显示", reply)
        self.assertIsNone(focus)
        _, trace = real_contact_reply("把黄色方块拿起来晃两下", scene)
        self.assertEqual(trace["reason"], "image_only")
        self.assertFalse(trace["control_valid"])

    def test_background_and_multiple_boxes(self):
        rgb = cv2.imread(str(RECORD/"0014.png"))[:,:,::-1].copy()
        rgb[330:386,250:305] = [20,40,100]
        self.assertFalse(list(candidates(rgb)))
        rgb[334:374,255:295] = rgb[334:374,310:350] = [220,200,50]
        rgb[374:390,310:350] = [20,40,100]
        self.assertEqual(len(list(candidates(rgb))), 2)

    def test_dec16_images(self):
        files = sorted((HERE/"logs/chat-20261216-190405-frames").glob("*.png"))
        self.assertEqual(len(files), 16)
        for f in files:
            self.assertEqual(len(list(candidates(cv2.imread(str(f))[:,:,::-1]))), 1, f.name)
