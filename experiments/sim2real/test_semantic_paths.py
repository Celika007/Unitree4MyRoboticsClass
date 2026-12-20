"""Semantic guards and simulation-only waypoint execution using the recorded OpenMV scene."""
from copy import deepcopy
import json
from pathlib import Path
import time
import unittest
from unittest.mock import patch

import numpy as np

from link import DT, JOINTCTRL, RATE, Link
from scene import build
from skill_runtime import SkillSession
from task_policy import (decode_gripper, dialogue_reply, policy_input, validate_plan, verify_gripper,
                         verify_directions, verify_intent)


class TestSemanticPaths(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model = build(lab_layout=Path(__file__).with_name("lab_layout.json"))
        cls.replay = json.loads((Path(__file__).parent/"logs/semantic-path-replay.json").read_text())

    def setUp(self):
        self.link = Link(self.model.actuator_ctrlrange.copy(), demo=True)
        self.session = SkillSession(self.link, self.model)
        self.q = np.array([0.,1.45,-1.1,-.35,0.,0.,-.4])
        self.row = self.replay["results"][2]
        self.plan = self.row["answer"]["plan"]
        self.scene = deepcopy(self.replay["scene"])

    def propose(self, plan=None, phrase=None):
        now = time.monotonic()
        self.link.update(self.q, JOINTCTRL, now)
        self.link.snapshot()
        self.scene["timestamp_monotonic"] = now
        self.session.scene = deepcopy(self.scene)
        return self.session.propose_plan(plan or self.plan, np.array(self.row["embedding"]), None,
                                         self.q, now, 0., phrase or self.row["question"], self.scene)

    def test_wrong_skill_and_false_success(self):
        for phrase in ["恢复到0位", "其他关节也恢复到0位", "把夹爪对准物块",
                       "不要张开夹爪", "张开夹爪了吗", "对准方块后再打开夹爪"]:
            for action in ["open", "close"]:
                with self.assertRaises(ValueError):
                    self.propose({"skill":"gripper","action":action}, phrase)
        self.assertIsNone(self.link.goal)
        text = dialogue_reply("所有关节已按指令恢复至0位，系统处于稳定状态。", "尚未执行")
        self.assertNotIn("已按指令", text)
        self.assertIn("尚未执行", text)
        with self.assertRaises(ValueError):
            verify_intent("只让第三关节回零", {"skill":"home"})

    def test_home_preserves_gripper(self):
        for phrase in ("恢复到0位","其他关节也恢复到0位"):
            report = self.propose({"skill":"home"}, phrase)
            self.assertEqual(report["control_modes"], ["sim_reset"])
            goal = self.session.apply(0.)
            np.testing.assert_array_equal(goal[:6], 0.)
            self.assertEqual(goal[6], self.q[6])
            np.testing.assert_array_equal(self.link.demo_reset, goal)
            self.assertIsNone(self.link.goal)
            self.session.hold()

    def test_home_returns_to_startup_pose_not_zero(self):
        self.link.initial = np.deg2rad([1.,2.,3.,4.,5.,6.,-.5])
        report = self.propose({"skill":"home"}, "回到原位")
        self.assertEqual(report["control_modes"], ["sim_reset"])
        goal = self.session.apply(0.)
        np.testing.assert_allclose(goal[:6], self.link.initial[:6])
        self.assertEqual(goal[6], self.q[6])
        self.session.hold()

    def test_physical_home_moves_joints_to_startup_pose(self):
        self.link.demo = False
        self.link.initial = np.deg2rad([2.,3.,4.,5.,6.,7.,-.4])
        report = self.propose({"skill":"home"}, "回到上电初始位置")
        self.assertEqual(report["control_modes"], ["joint_home"])
        goal = self.session.apply(0.)
        np.testing.assert_allclose(goal[:6], self.link.initial[:6])
        self.assertEqual(goal[6], self.q[6])
        np.testing.assert_allclose(self.link.goal[:6], self.link.initial[:6])

    def test_open_to_vs_by_from_nonzero_and_close_variants(self):
        for question, label, expected in (("打开夹爪至40度","C",40),
                                           ("张开夹爪30度","D",30-np.rad2deg(self.q[6])),
                                           ("合上夹爪","A",0), ("合拢夹爪","A",0),
                                           ("使夹爪归零","A",0), ("夹爪也合拢","A",0)):
            plan = decode_gripper(label, question)
            report = self.propose(plan,question)
            self.assertAlmostEqual(report["gripper_target_opening_deg"],expected)
            np.testing.assert_allclose(self.session.pending[0][:6], self.q[:6])
        with self.assertRaises(ValueError):
            verify_gripper("打开夹爪至40度",decode_gripper("D","打开夹爪至40度"))
        for text in ["不要合上夹爪","合上夹爪了吗？","只描述夹爪归零的过程"]:
            with self.assertRaises(ValueError):
                verify_intent(text,decode_gripper("A",text))

    def test_same_motion_same_lower_input(self):
        plan = {"skill":"move","delta_cm":[0,0,10]}
        phrases = ["夹爪末端上移10厘米","夹爪末端z轴上移10厘米","把末端往上抬十公分"]
        self.assertEqual(len({policy_input(p, plan, {})[0] for p in phrases}),1)
        with self.assertRaises(ValueError):
            verify_directions("夹爪末端沿z轴下移10厘米",plan)

    def test_front_preserves_gripper_and_differs_from_center(self):
        center = self.propose()["tcp_waypoints_m"][-1]
        front = dict(self.plan,side="base")
        report = self.propose(front,"把夹爪伸至黄色立方体前")
        target = report["tcp_waypoints_m"][-1]
        self.assertAlmostEqual(target[2],center[2])
        self.assertGreater(np.linalg.norm(center[:2])-np.linalg.norm(target[:2]),.054)
        self.assertEqual(self.session.pending[0][6],self.q[6])
        with self.assertRaises(ValueError):
            self.propose(front,"把夹爪对准立方体")

    def test_synchronized_approach_from_box(self):
        self.q = np.deg2rad([-16.6718,109.9116,-68.8043,48.8926,0,.0317,0])
        self.propose(phrase="把夹爪对准立方体")
        self.link.update(self.q,JOINTCTRL,time.monotonic())
        self.session.apply(0.)
        self.assertTrue(self.link.synchronized)
        self.link.update(self.q,JOINTCTRL,time.monotonic())
        delta = self.link.goal-self.q
        np.testing.assert_allclose(self.link.reference-self.q,
                                   delta*(RATE*DT/max(RATE*DT,np.max(abs(delta)))),atol=1e-12)

    def test_sim_skills_rejected_by_physical_mode(self):
        self.link.demo = False  # no socket was created
        with self.assertRaisesRegex(ValueError,"只开放仿真"):
            self.propose(self.plan,self.row["question"])
        report = self.propose({"skill":"home"}, "恢复到0位")
        self.assertEqual(report["control_modes"], ["joint_home"])
        with self.assertRaises(ValueError):
            self.link.reset_sim_arm()
        self.assertIsNone(self.link.goal)

    def test_align_preflight_and_loss(self):
        report = self.propose()
        self.assertEqual(report["lower_branch"], "direct")
        self.assertEqual(report["control_modes"], ["joint_approach","action-head"])
        cube = next(o for o in self.scene["objects"] if o["id"] == "cube-1")
        target = np.array(cube["center_m"])+[0.,0.,.105]
        np.testing.assert_allclose(report["tcp_waypoints_m"][-1],target)
        self.assertAlmostEqual(self.session.pending[0][6], self.q[6])
        self.link.update(self.q, JOINTCTRL, time.monotonic())
        self.session.apply(0.)
        self.session.scene = None
        self.assertIsNone(self.session.poll(0.))
        self.assertEqual(self.session.active["current_mode"], "vision_hold")
        np.testing.assert_array_equal(self.link.goal, self.q)
        self.session.active["paused"] -= .4
        self.session.last_tick = 0.
        self.assertIn("中止",self.session.poll(0.))
        self.assertIsNone(self.session.active)
        np.testing.assert_array_equal(self.link.goal, self.q)

    def test_wrong_target_or_missing_semantics(self):
        with self.assertRaises(ValueError):
            validate_plan(dict(self.plan, path=["close"]))
        with self.assertRaises(ValueError):
            self.propose(phrase="对准快递盒")
        for obj in self.scene["objects"]:
            obj["semantic_match"] = False
        with self.assertRaises(ValueError):
            self.propose()
        self.assertIsNone(self.link.goal)

    def test_lower_controller_selection(self):
        job = {"embedding":np.array(self.row["embedding"]), "chunk":[]}
        error = np.array([.02, 0., 0.])
        mode, delta = self.session.cartesian_step(job, error, np.zeros(3), "auto")
        self.assertEqual(mode, "action-head")
        self.assertGreater(delta[0], 0.)
        mode, delta = self.session.cartesian_step(job, error/10, np.zeros(3), "auto")
        self.assertEqual(mode, "servo")
        self.assertEqual(job["chunk"], [])
        job["chunk"] = [-error]
        mode, delta = self.session.cartesian_step(job, error, np.zeros(3), "auto")
        self.assertEqual(mode, "servo")
        np.testing.assert_allclose(delta, error)

    def test_moved_target_invalidates_preview(self):
        self.propose()
        for obj in self.session.scene["objects"]:
            obj["center_m"][0] += .025
        self.link.update(self.q, JOINTCTRL, time.monotonic())
        with self.assertRaisesRegex(ValueError,"移动"):
            self.session.apply(0.)
        self.assertIsNone(self.link.goal)
        self.assertIsNone(self.session.pending)

    def test_closed_loop_alignment_from_zero_after_short_loss(self):
        self.session.controller = "auto"
        self.q[:6] = 0.
        now = time.monotonic()
        with patch("time.monotonic", side_effect=lambda: now):
            self.propose()
            self.session.apply(0.)
            for i in range(12000):
                now += .004
                self.link.update(self.q, JOINTCTRL, now)
                self.q += .15*(self.link.reference-self.q)
                if i % 6 == 0:
                    self.scene["timestamp_monotonic"] = now
                    self.session.scene = None if 100 < i < 128 else self.scene
                    result = self.session.poll(0.)
                    if result:
                        break
        self.assertIn("仿真已对准", result or "")
        self.assertAlmostEqual(self.q[6], -.4)
        self.assertLess(self.session.last_metrics["tcp_error_mm"], 1.)
        history = self.session.last_metrics["mode_history"]
        for mode in ("joint_approach","vision_hold","action-head","servo"):
            self.assertIn(mode, history)
