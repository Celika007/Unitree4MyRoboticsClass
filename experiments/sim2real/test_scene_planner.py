"""Offline tests for the lab collision model, menus and cross-turn references."""
import json
from pathlib import Path
import time
import unittest
from unittest.mock import patch

import mujoco as mj
import numpy as np

import protections
from chat_control import PathCheck
from scene import build
from scene_planner import referent, select_plan
from skill_runtime import Kinematics
from task_policy import verify_intent

HERE = Path(__file__).parent


class LabTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model = build(lab_layout=HERE/"lab_layout.json")
        cls.guarded = build(lab_layout=HERE/"lab_layout.json",hardware_guard=True)
        cls.events = {r["epoch"]:r for r in map(json.loads,
                      (HERE/"logs/chat-20261216-183521.jsonl").read_text().splitlines())
                      if r["kind"]=="scene_input"}

    def setUp(self):
        patcher = patch.object(protections,"ENFORCE_COLLISION_AND_LIMITS",True)
        patcher.start()
        self.addCleanup(patcher.stop)

    def test_finite_surfaces_shared_with_hardware_and_default_viewer(self):
        for model in (self.model,self.guarded,build(hardware_guard=True)):
            self.assertFalse(np.any(model.geom_type == mj.mjtGeom.mjGEOM_PLANE))
            for name,z in (("base_table_sketch",0.),("operation_table_sketch",-.09)):
                geom = model.geom(name)
                self.assertTrue(geom.contype[0] and geom.conaffinity[0])
                self.assertAlmostEqual(geom.pos[2]+geom.size[2],z)

    def test_recorded_descents_and_table_collision(self):
        kin = Kinematics(self.model)
        checker = PathCheck(self.model)
        guarded = PathCheck(self.guarded)
        for epoch,depth in [(13,.06),(18,.10),(20,.03),(21,.02)]:
            q = np.deg2rad(self.events[epoch]["measured_deg"])
            start,rot = kin.pose(q)
            end = kin.solve(start-[0,0,depth],q,rot)
            self.assertEqual(checker.check(q,end,synchronized=True),
                             guarded.check(q,end,synchronized=True))
            if epoch==18:
                below = kin.solve(start-[0,0,.12],q,rot)
                for path in (checker,guarded):
                    with self.assertRaisesRegex(ValueError,"蓝板"):
                        path.check(q,below,synchronized=True)


class GroundingTests(unittest.TestCase):
    def setUp(self):
        self.cube = dict(id="cube-8",candidate="yellow_cube",qwen_crop="yellow_cube",
                         center_m=[.43,-.02,-.065],semantic_match=True)
        self.context = dict(scene_estimate=dict(objects=[self.cube]),
                            focus=dict(id="cube-8",candidate="yellow_cube",time=time.monotonic()))

    def select(self, text):
        with patch("scene_planner.choose", side_effect=lambda p,r,q,options,*args: (options[1] if args else options[-1],{})):
            return select_plan(None,None,text,self.context,read_only=False,height_cm=8,front=False)

    def test_question_then_reference_uses_current_measurement(self):
        plan,reply,focus,_ = self.select("黄色方块在哪")
        self.assertIsNone(plan)
        self.assertIn("cube-8",reply)
        self.context["focus"] = focus
        self.assertEqual(self.select("夹爪移动到那里就行")[0]["object"],"cube-8")
        self.cube["id"] = "cube-9"
        self.assertIsNone(self.select("移动到那里")[0])
        self.cube["id"] = "cube-8"
        focus["time"] -= 121
        self.assertIsNone(referent([self.cube],focus))

    def test_absent_object_or_fixture_never_defaults_to_visible_cube(self):
        for text in ["夹爪对准camera","对准基座","移到纸箱上方"]:
            self.assertIsNone(self.select(text)[0])
        self.cube["semantic_match"] = False
        self.assertIsNone(self.select("把末端指向黄色方块")[0])

    def test_intent_checks_remain_in_force(self):
        for text in ["复位关节","回到原位"]:
            verify_intent(text,{"skill":"home"},grounded=True)
        for text in ["不要复位关节","复位第三关节","夹爪归零"]:
            with self.assertRaises(ValueError):
                verify_intent(text,{"skill":"home"},grounded=True)
