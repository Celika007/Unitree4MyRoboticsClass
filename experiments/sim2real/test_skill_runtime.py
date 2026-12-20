"""Task/controller separation and closed-loop trajectory regression tests."""
import time
import unittest
from unittest.mock import patch

import mujoco as mj
import numpy as np

import protections
from link import JOINTCTRL, Link
from scene import build
from skill_runtime import SkillSession
from task_policy import validate_plan, verify_units, verify_directions, normalize_plan, verify_gripper


class TestSkills(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model = build()

    def setUp(self):
        for name in ("ENFORCE_COLLISION_AND_LIMITS","ENFORCE_STALL_STOP"):
            patcher = patch.object(protections,name,True)
            patcher.start()
            self.addCleanup(patcher.stop)
        self.q = np.array([0, 1.45, -1.1, -.35, 0, 0, -.4])
        self.link = Link(self.model.actuator_ctrlrange.copy(), demo=True)
        self.link.update(self.q, JOINTCTRL, time.monotonic())
        self.link.snapshot()
        self.session = SkillSession(self.link, self.model)
        self.embedding = np.r_[0,0,0,1,0,0,np.zeros(128)]

    def propose(self, plan, question="执行末端任务"):
        self.link.update(self.q, JOINTCTRL, time.monotonic())
        return self.session.propose_plan(plan, self.embedding, None, self.q, time.monotonic(), 0., question)

    def test_schema_cannot_contain_joint_angles(self):
        with self.assertRaises(ValueError):
            validate_plan({"skill":"move", "delta_cm":[0,0,1], "joint_deg":[0]*7})
        with self.assertRaises(ValueError):
            validate_plan({"skill":"move", "delta_cm":[0,0,float("nan")]})
        with self.assertRaises(ValueError):
            validate_plan({"skill":"path", "steps_cm":[[0,0,1]]})
        with self.assertRaisesRegex(ValueError,"物理单位"):
            verify_units("先降低五毫米再沿X负向五毫米",
                         {"skill":"path","steps_cm":[[0,0,-5],[-5,0,0]]})
        verify_units("先降低五毫米再沿X负向五毫米",
                     {"skill":"path","steps_cm":[[0,0,-.5],[-.5,0,0]]})
        with self.assertRaisesRegex(ValueError,"坐标方向"):
            verify_directions("先降低五毫米，接着沿基座X轴负方向移动五毫米。",
                {"skill":"path","steps_cm":[[-.5,0,0],[0,-.5,0]]})
        verify_directions("先抬高两厘米，再沿Y轴正方向走三厘米。",
            {"skill":"path","steps_cm":[[0,0,2],[0,3,0]]})

    def test_vlm_segments_convert_units_without_interpreting_utterances(self):
        raw={"skill":"path","segments":[
            {"axis":"z","direction":"negative","distance":5,"unit":"mm"},
            {"axis":"x","direction":"negative","distance":.5,"unit":"cm"}]}
        self.assertEqual(normalize_plan(raw),
                         {"skill":"path","steps_cm":[[0,0,-.5],[-.5,0,0]]})
        with self.assertRaises(ValueError):
            normalize_plan({"skill":"move","segments":[
                {"axis":"z","direction":"positive","distance":True,"unit":"cm"}]})
        with self.assertRaises(ValueError):
            normalize_plan({"skill":"move","delta_cm":[0,0,1]})

    def test_waypoints_are_cumulative_and_ik_uses_measured_start(self):
        plan={"skill":"path", "steps_cm":[[0,0,1],[1,0,0],[0,0,-.5]]}
        report=self.propose(plan)
        start=np.array(report["tcp_start_m"])
        np.testing.assert_allclose(np.array(report["tcp_waypoints_m"])-start,
                                   [[0,0,.01],[.01,0,.01],[.01,0,.005]], atol=1e-12)
        end,_=self.session.kin.pose(self.session.pending[0])
        self.assertLess(np.linalg.norm(end-(start+[.01,0,.005])), .0007)
        self.assertIsNone(self.link.goal)

    def test_visual_skills_cannot_use_simulation_truth(self):
        for skill in ("pick","push","hover"):
            with self.assertRaisesRegex(ValueError,"标定"):
                params = {"cm":8} if skill == "hover" else {"destination":"桌面"}
                self.propose({"skill":skill,"object":"绿色杯子", **params})
        self.assertIsNone(self.link.goal)

    def test_veto_negation_branch_conflict_and_stale_feedback(self):
        plan={"skill":"move","delta_cm":[0,0,1]}
        with self.assertRaisesRegex(ValueError,"否定"):
            self.propose(plan,"不要动机械臂")
        self.session.group="D"
        with self.assertRaisesRegex(ValueError,"技能头"):
            self.propose(plan)
        self.session.group="A2.0"
        self.propose(plan)
        with self.assertRaises(ValueError):
            self.session.apply(2.)

    def test_streaming_reference_is_not_reset_and_stop_cancels(self):
        self.propose({"skill":"move","delta_cm":[0,0,1]})
        self.session.apply(0.)
        self.link.reference=self.q+.0001
        reference=self.link.reference.copy()
        self.link.retarget(self.q+.001)
        np.testing.assert_array_equal(self.link.reference, reference)
        self.session.hold()
        self.assertIsNone(self.session.active)
        np.testing.assert_array_equal(self.link.goal, self.q)

    def test_gripper_quantity_and_relative_absolute_convention(self):
        for phrase, plan, expected in (
                ("夹爪张开25度", {"skill":"gripper","delta_opening_deg":25}, self.q[6]-np.deg2rad(25)),
                ("夹爪张开到25度", {"skill":"gripper","opening_deg":25}, -np.deg2rad(25)),
                ("夹爪合拢10度", {"skill":"gripper","delta_opening_deg":-10}, self.q[6]+np.deg2rad(10))):
            verify_gripper(phrase, plan)
            report = self.propose(plan, phrase)
            self.assertAlmostEqual(report["joint_goal_deg"][6], np.rad2deg(expected))
            np.testing.assert_allclose(self.session.pending[0][:6], self.q[:6])
        for bad in (None, {"skill":"gripper","action":"open"}, {"skill":"gripper","opening_deg":25}):
            with self.assertRaisesRegex(ValueError,"角度校验"):
                verify_gripper("夹爪张开25度", bad)
        with self.assertRaises(ValueError):
            self.propose({"skill":"gripper","delta_opening_deg":90}, "夹爪张开90度")
        for bad in (True, float('nan'), 91):
            with self.assertRaises(ValueError):
                validate_plan({"skill":"gripper","opening_deg":bad})


if __name__=="__main__":
    unittest.main()
