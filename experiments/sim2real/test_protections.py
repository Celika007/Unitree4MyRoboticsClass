"""With protections.py flags False, the five listed gates are bypassed."""
from copy import copy
from dataclasses import asdict, replace
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np

import protections
from link import JOINTCTRL, Link, validate_target
from pick_evidence import paired_feedback
from pick_path import BenchCheck, PickPose, plan_route
from real_pick import RealPick
from test_real_pick import RecordedPick
from twin.path_mpc import HARD_MM, PathMPC

FLAGS = ("ENFORCE_SURVEYED_STATION","ENFORCE_STALL_STOP",
         "ENFORCE_VISION_PAIRING","ENFORCE_COLLISION_AND_LIMITS",
         "REQUIRE_PHASE_CONFIRM")


class Bypass(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        RecordedPick.setUpClass()
        cls.R = RecordedPick

    def setUp(self):
        for name in FLAGS:
            patcher = patch.object(protections,name,False)
            patcher.start()
            self.addCleanup(patcher.stop)
        self.link = Mock(demo=False,port=object(),mode=1,goal=None)
        self.link.limits = self.R.check.model.actuator_ctrlrange.copy()
        self.link.snapshot.return_value = (self.R.q,"ready")
        self.pick = RealPick(self.link,Mock())
        self.addCleanup(self.pick.shutdown)

    def start_without_survey(self):
        response = dict(question="抓起黄色方块",answer=dict(pick_request=asdict(self.R.decision)),
                        started=self.R.now-3,semantics=self.R.scene)
        candidate = replace(self.R.route,checker=copy(self.R.route.checker))
        with patch("real_pick.plan_route",return_value=candidate) as self.plan:
            self.pick.propose(response,self.R.scene,self.R.now)
            self.pick.future.result(timeout=5)
        self.pick.poll(self.R.scene,self.R.rgb,self.R.now)
        self.pick.poll(self.R.scene,self.R.rgb,self.R.now+.02)

    def test_camera_station_and_automatic_phase_confirm(self):
        self.start_without_survey()
        p = self.pick
        self.assertIsNone(p.station)
        self.assertTrue(p.reviewed)
        station = self.plan.call_args.args[0]
        self.assertIsInstance(station,PickPose)
        self.assertNotIsInstance(station,type(self.R.point))
        self.assertEqual(station,PickPose.camera_estimate(self.R.cube))
        self.assertEqual(p.state,"following")
        self.link.apply.assert_called_once()
        # After finishing a segment the next phase starts without another click.
        p._advance(p.segment.q[-1],self.R.now+.1,None)
        self.assertEqual(p.index,1)
        self.assertTrue(p.pending)
        self.link.mode,self.link.goal = JOINTCTRL,p.command.copy()
        self.link.snapshot.return_value = (p.segment.q[-1].copy(),"ready")
        self.pick.poll(self.R.scene,self.R.rgb,self.R.now+.2)
        self.assertEqual(p.state,"following")
        self.assertEqual(p.index,1)

    def test_large_following_error_and_lead_are_not_fatal(self):
        q = np.zeros(7)
        far = q.copy(); far[2] += np.deg2rad(20)
        self.assertFalse(self.pick._within(far,q))
        stage = SimpleNamespace(duration=4.,timing=np.array([0.,4.]),
                                xyz=np.array([[0.,0.,0.],[0.,0.,.032]]))
        ref = np.array([0.,0.,8.])
        advance,_ = PathMPC().solve(stage,1.,.05,ref-[0.,0.,HARD_MM+10.],ref,ref,0.)
        self.assertGreater(advance,0.)
        link = Link(np.tile([-3.,3.],(7,1)),demo=True)
        link.demo = False
        link.heartbeat = 10.
        self.assertIsNone(link.update(q,2,10.))
        with patch("link.time.monotonic",return_value=10.):
            link.apply(q)
        self.assertIsNotNone(link.update(q+.3,2,10.008))

    def test_unpaired_vision_and_missing_evidence_do_not_block(self):
        stale = dict(payload=dict(q_rad=[0.]*7,age_ms=500,mode=1))
        paired_feedback(stale,self.R.q)
        with self.assertRaises(ValueError), patch.object(protections,"ENFORCE_VISION_PAIRING",True):
            paired_feedback(stale,self.R.q)
        self.pick.evidence = Mock(count=0,last_good=None)
        self.pick.state = "ready"
        self.pick.lost_since = 0.
        self.pick.route = replace(self.R.route,checker=copy(self.R.route.checker))
        self.pick.reviewed = True
        self.assertTrue(self.pick.can_confirm)

    def test_collision_margin_and_joint_limits_do_not_abort(self):
        validate_target(np.full(7,10.),self.R.q,self.link.limits)
        s = next(s for s in self.R.route.segments if s.name=="descend")
        obstacle = dict(center_m=self.R.point.center.tolist(),size_m=[.1,.07,.04],yaw_deg=0)
        check = BenchCheck(self.R.point,[obstacle],self.R.q)
        point,metrics = check.screen(s.q[-1],"descend")
        self.assertEqual(point.shape,(3,))
        self.assertEqual(metrics.shape,(4,))
        self.assertTrue(np.isfinite(check.monitor(self.R.q)).all())

    def test_planning_without_collision_screen_still_returns_route(self):
        item = dict(self.R.cube,center_m=[.38864,-.02362,-.07844],yaw_deg=-9.58)
        pose = PickPose.camera_estimate(item)
        decision = replace(self.R.decision,cycles=2)
        with patch("mujoco.mj_step",side_effect=AssertionError("static geometry only")):
            route = plan_route(pose,item,decision,self.R.q)
        self.assertIn("descend",[stage.name for stage in route.segments])


if __name__ == "__main__":
    unittest.main()
