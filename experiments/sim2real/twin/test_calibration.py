"""Intrinsic calibration and recording metadata, using known synthetic cameras."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import cv2
import numpy as np

if "." in __package__:
    from ..calibrate_camera import board_points, fit, sources
else:
    from calibrate_camera import board_points, fit, sources

from .rig import LAYOUT, REFERENCE, estimate_camera, read


class CalibrationTests(unittest.TestCase):
    size = (640,480)
    shape = (9,6)
    K = np.array([[560.,0,319.5],[0,564.,239.5],[0,0,1.]])
    D = np.array([-.09,.015,.001,-.001,0.])

    def pictures(self, tilted=True):
        obj = board_points(self.shape,20.)
        rng = np.random.default_rng(912)
        views = []
        for i in range(18):
            r = rng.uniform(-.5,.5,3) if tilted else np.zeros(3)
            t = rng.uniform([-.16,-.1,.44],[.04,.04,.63])
            uv = cv2.projectPoints(obj,r,t,self.K,self.D)[0].reshape(-1,2)
            uv += rng.normal(0,.03,uv.shape)
            views.append((str(i),uv))
        return views

    def test_cross_validation_and_reversed_frame_duplicates(self):
        views = self.pictures()
        copies = [(name+"-dup",p[::-1]+.1) for name,p in views]
        result = fit(views+copies,self.size,self.shape,20.)
        self.assertEqual(result["distinct"],18)
        self.assertEqual(len(result["held_out"]),18)
        self.assertEqual({x["fold"] for x in result["held_out"]},set(range(4)))
        self.assertLess(result["held_out_p95_px"],.15)
        np.testing.assert_allclose(np.array(result["K"])[:2],self.K[:2],atol=2.)
        self.assertFalse(result["control_valid"])

    def test_degenerate_recordings_are_not_calibrations(self):
        for views in (self.pictures()[:1]*30,self.pictures(tilted=False),[]):
            with self.assertRaises(ValueError):
                fit(views,self.size,self.shape,20.)
        for length in (np.nan,-1,0):
            with self.assertRaises(ValueError):
                board_points(self.shape,length)

    def test_capture_manifest_excludes_other_files_and_enforces_rotation(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp)
            for name,angle in (("a",180),("b",0)):
                (path/name).mkdir()
                d = dict(meta=dict(rotation_deg=angle),rows=[dict(file="0000.png")])
                (path/name/"frames.json").write_text(json.dumps(d))
                (path/name/"pair.png").touch()
            images,rotation = sources([path/"a"])
            self.assertEqual(images,[path/"a/0000.png"])
            self.assertEqual(rotation,180)
            with self.assertRaises(ValueError):
                sources([path/"a",path/"b"])
            with self.assertRaisesRegex(ValueError,"180"):
                estimate_camera(None,read(REFERENCE),read(LAYOUT),dict(size=self.size,rotation_deg=0))
