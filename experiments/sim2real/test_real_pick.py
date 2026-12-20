"""Offline checks against real archived images and packet fixtures. No device I/O."""
from copy import copy
from dataclasses import asdict,replace
import json
from pathlib import Path
import unittest
from unittest.mock import Mock,patch

import cv2
import mujoco as mj
import numpy as np

import protections
from parcel_scene import RealParcelTracker
from pick_evidence import CubeEvidence,contact_candidate,load_stats,matched_scene,request_target
from pick_path import BenchCheck,PickPose,Station,plan_route
from real_pick import RealPick
from robot_chat import ChatWindow,CommandOverlay
from task_policy import TaskPolicy
from twin.language import Decision
from twin.payload import tcp_from_encoders,yellow_roi


HERE = Path(__file__).resolve().parent
FRAMES = HERE/"logs/explicit/live-20261218/cube-visibility/paired-corners"
CHAT = HERE/"logs/chat-20261218-152643.jsonl"


def recorded():
    rows = json.loads((FRAMES/"frames.json").read_text())["rows"]
    tracker = RealParcelTracker(HERE/"lab_layout.json",{r["t"]:r for r in rows}.get,grid_only=False)
    for row in rows:
        rgb = cv2.imread(str(FRAMES/row["file"]))[:,:,::-1].copy()
        s = tracker.update(rgb,row["t"])
        if s["fixed_reference"]:
            yield s,rgb


def packets(now, angle=-40., load=.95, speed=0.):
    return [(now-.22+.004*i,np.deg2rad(angle),load,speed) for i in range(55)]


class RecordedPick(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.frames = list(recorded())
        cls.scene,cls.rgb = cls.frames[-1]
        cls.q = np.array(cls.scene["payload"]["q_rad"])
        cls.cube = next(o for o in cls.scene["objects"] if o["candidate"]=="yellow_cube")
        cls.cube.update(qwen_crop="yellow_cube",semantic_match=True)
        cls.decision = Decision("hold",cls.cube["instance_id"])
        # A numerical survey fixture for regression only. Never a physical configuration.
        cls.point = Station.parse("350 -18 -90 -15")
        with patch("mujoco.mj_step",side_effect=AssertionError("No dynamics in a static preflight")):
            cls.route = plan_route(cls.point,cls.cube,cls.decision,cls.q)
        cls.check = BenchCheck(cls.point,[],cls.q)
        cls.now = cls.scene["timestamp_monotonic"]+.1

    def setUp(self):
        for name in ("ENFORCE_SURVEYED_STATION","ENFORCE_STALL_STOP",
                     "ENFORCE_VISION_PAIRING","ENFORCE_COLLISION_AND_LIMITS",
                     "REQUIRE_PHASE_CONFIRM"):
            patcher = patch.object(protections,name,True)
            patcher.start()
            self.addCleanup(patcher.stop)
        self.link = Mock(demo=False,port=object(),mode=1,goal=None)
        self.link.limits = self.check.model.actuator_ctrlrange.copy()
        self.link.snapshot.return_value = (self.q,"ready")
        self.record = Mock()
        self.pick = RealPick(self.link,self.record)
        self.addCleanup(self.pick.shutdown)

    def test_both_actual_grasp_requests_route_to_local_review(self):
        with CHAT.open() as file:
            rows = [json.loads(line) for line in file if '"model_answer"' in line]
        samples = [r for r in rows if isinstance(r.get("model_raw"),dict)
                   and r["model_raw"].get("tool")=="real_contact_gate"]
        self.assertEqual(len(samples),2)
        for row in samples:
            decision = Decision(**row["model_raw"]["decision"])
            policy = TaskPolicy.__new__(TaskPolicy)
            with patch("twin.language.Qwen.from_policy") as model:
                model.return_value.calls = []
                model.return_value.decide.return_value = decision
                reply,_,_ = policy.ask_task(None,row["question"],
                    dict(mode="real_z1",scene_estimate=row["semantics"]))
            self.assertIsNone(reply["plan"])
            self.assertNotIn("保护面",reply["reply"])
            item,d = request_target(row["question"],reply["pick_request"],row["semantics"])
            self.assertEqual(d,decision)
            self.assertEqual(item["id"],"cube-4")
        self.link.apply.assert_not_called()

    def test_recorded_optics_do_not_become_authority(self):
        view = CubeEvidence(self.cube,self.scene,self.point)
        for scene,rgb in self.frames:
            self.assertFalse(scene["control_valid"])
            self.assertTrue(view.observe(scene,rgb,scene["timestamp_monotonic"]+.1,"approach"))
        self.assertEqual(view.count,14)
        self.assertGreater(np.linalg.norm(self.scene["cube_view"]["pnp_vs_surface_mm"][:2]),50)
        self.assertEqual(view.rises,0)
        with self.assertRaises(ValueError):
            view.anchor_contact()

    def test_continuity_rates_and_alignment(self):
        segs = self.route.segments
        np.testing.assert_array_equal(segs[0].q[0],self.q)
        for a,b in zip(segs,segs[1:]):
            np.testing.assert_array_equal(a.q[-1],b.q[0])
        for s in segs:
            dt = np.diff(s.timing)
            v = np.diff(s.q,axis=0)/dt[:,None]
            acceleration = np.diff(v,axis=0,prepend=np.zeros((1,7)),append=np.zeros((1,7)))
            acceleration /= ((np.r_[0.,dt]+np.r_[dt,0.])*.5)[:,None]
            self.assertLess(np.rad2deg(abs(v).max()),6.001)
            self.assertLess(np.rad2deg(abs(acceleration).max()),18.001)
            self.assertLess((np.linalg.norm(np.diff(s.xyz,axis=0),axis=1)/dt).max(),.01201)
            self.assertGreater(s.min_mm[0],9)
            self.assertGreater(s.min_mm[1],5)
            np.testing.assert_allclose(s.at(s.duration),s.q[-1],atol=1.e-9)
        phases = {s.name:s for s in segs}
        self.assertGreater(phases["descend"].min_mm[2],10.)
        self.assertLess(np.max(np.ptp(phases["descend"].xyz[:,:2],axis=0)),.00005)
        self.assertGreater(self.route.first_touch_deg,self.route.contact_deg)
        self.assertAlmostEqual(self.route.contact_deg,40.,delta=.5)
        self.assertAlmostEqual(phases["proof"].xyz[-1,2]-phases["seat"].xyz[-1,2],.022,places=5)
        self.assertEqual(self.route.report()["hardware_commands"],0)
        self.assertNotIn("shake",phases)
        json.dumps(self.route.report(),allow_nan=False)

    def test_contact_patch_follows_station_without_moving_the_bench(self):
        s = next(s for s in self.route.segments if s.name=="descend")
        self.assertLess(s.xyz[-1,2],-.05)
        self.assertFalse(any(self.check.model.geom(i).name.startswith("bench_guard")
                             for i in range(self.check.model.ngeom)))
        # Same finger pose, but the reviewed contact area is now 15 cm away.
        other = Station(.5,-.018,-.090,-15)
        check = BenchCheck(other,[],self.q)
        np.testing.assert_allclose(check.model.geom("operation_table_sketch").pos,
                                   self.check.model.geom("operation_table_sketch").pos)
        with self.assertRaisesRegex(ValueError,"接触|边缘"):
            check.screen(s.q[-1],"descend")
        obstacle = dict(center_m=self.point.center.tolist(),size_m=[.1,.07,.04],yaw_deg=0)
        check = BenchCheck(self.point,[obstacle],self.q)
        with self.assertRaisesRegex(ValueError,"接触|物体"):
            check.screen(s.q[-1],"descend")

    def test_folded_pick_unfolds_before_wrist_rotation_then_reaches_negative_z(self):
        # 19:39 OpenMV preview only, with the original encoder offsets.
        q = np.deg2rad([.2265,-.2104,-.4138,-7.9835,-4.0791,.1092,-.7339])
        item = dict(self.cube,center_m=[.38864,-.02362,-.07844],yaw_deg=-9.58)
        pose = PickPose.camera_estimate(item)
        decision = replace(self.decision,cycles=2)
        with patch("mujoco.mj_step",side_effect=AssertionError("static geometry only")):
            route = plan_route(pose,item,decision,q)
        self.assertIn("link02 ↔ link04",route.folded_mm)
        approach,down = route.segments[:2]
        folded = np.rad2deg(q[2]-approach.q[:,2])<=4.
        self.assertGreater(folded.sum(),2)
        np.testing.assert_allclose(approach.q[folded,3],q[3])
        self.assertAlmostEqual(down.xyz[-1,2]*1000,-73.44,delta=.02)
        self.assertGreater(down.min_mm[0],12.9)
        self.assertIn("shake",[stage.name for stage in route.segments])
        self.assertEqual(route.report()["hardware_commands"],0)
        self.link.apply.assert_not_called()

    def test_native_viewer_overlay_has_no_effect_on_encoder_display(self):
        m = self.check.model
        overlay = CommandOverlay(m)
        before = self.check.data.qpos.copy()
        scene = mj.MjvScene(m,maxgeom=512)
        overlay.update(scene,None,self.route.segments[0].q[-1],self.route.line())
        self.assertGreater(scene.ngeom,50)
        preview_color = scene.geoms[scene.ngeom-1].rgba.copy()
        self.assertGreater(preview_color[0],preview_color[1])
        overlay.update(scene,None,None,self.route.line(),self.point.rectangle())
        reviewed_color = scene.geoms[0].rgba
        self.assertGreater(reviewed_color[1],reviewed_color[0])
        np.testing.assert_array_equal(before,self.check.data.qpos)
        overlay.update(scene,None,None)
        self.assertEqual(scene.ngeom,0)

    def test_reject_other_identity_negation_and_stale_pose(self):
        for text in ["不要夹起黄色方块","如果看到手势就夹起来","抓快递盒","复位","夹起它晃两下"]:
            with self.subTest(text=text), self.assertRaises(ValueError):
                request_target(text,asdict(self.decision),self.scene)
        other = dict(self.cube,generation=999)
        with self.assertRaisesRegex(ValueError,"重新注册"):
            matched_scene(other,self.scene,self.point,self.q)
        changed = self.q.copy()
        changed[6] -= .5
        with self.assertRaisesRegex(ValueError,"七轴"):
            matched_scene(self.cube,self.scene,self.point,changed)
        for invalid in ("nan 0 -90 0", "350 -18 9000 -15", "350 -18 -90", "350 -18 -90 inf"):
            with self.assertRaises(ValueError):
                self.pick.survey(invalid,self.now)
        with self.assertRaisesRegex(ValueError,"实测工位"):
            Station(.5,-.018,-.090,-15).agrees(self.cube)

    def propose(self, survey=True):
        if survey:
            self.pick.survey("350 -18 -90 -15",self.now)
        response = dict(question="抓起黄色方块",answer=dict(pick_request=asdict(self.decision)),
                        started=self.now-3,semantics=self.scene)
        candidate = replace(self.route,checker=copy(self.route.checker))
        with patch("real_pick.plan_route",return_value=candidate):
            self.pick.propose(response,self.scene,self.now)
            self.pick.future.result(timeout=5)
        self.pick.poll(self.scene,self.rgb,self.now)
        self.link.apply.assert_not_called()
        self.link.retarget.assert_not_called()

    def warm(self):
        for k in (1,2):
            scene = dict(self.scene,timestamp_monotonic=self.now+k*.15-.1)
            self.pick.poll(scene,self.rgb,self.now+k*.15)
        return scene,self.now+.30

    def test_no_survey_has_preview_but_no_control_target(self):
        self.propose(False)
        self.assertEqual(self.pick.state,"preview")
        self.assertFalse(self.pick.pending)
        self.assertIsNotNone(self.pick.route)
        with self.assertRaises(ValueError):
            self.pick.confirm(self.pick.token,self.scene,self.rgb,self.now)
        self.link.apply.assert_not_called()
        self.link.retarget.assert_not_called()

    def test_camera_request_does_not_require_encoder_packet_in_qwen_image(self):
        # 2026-12-18 22:00. There was current controller feedback, but no
        # packet paired with this photo. Its estimated support is below -95 mm.
        cube = dict(self.cube,geometry="grid_base_pnp",center_m=[.4018,-.0482,-.074])
        scene = dict(self.scene,payload={"state":"missing_feedback"},
                     position_source="grid_base_pnp",objects=[cube])
        policy = TaskPolicy.__new__(TaskPolicy)
        with patch("twin.language.Qwen.from_policy") as model:
            model.return_value.calls = []
            model.return_value.decide.return_value = self.decision
            answer,_,_ = policy.ask_task(None,"夹起黄色方块",
                dict(mode="real_z1",scene_estimate=scene))
        self.assertEqual(answer["pick_request"],asdict(self.decision))
        req = dict(question="夹起黄色方块",answer=answer,started=self.now-1,semantics=scene)
        newer = dict(scene,objects=[dict(cube,center_m=[.4077,-.0531,-.0755])])
        with patch("real_pick.plan_route",return_value=self.route) as plan:
            self.pick.propose(req,newer,self.now)
            self.pick.future.result(timeout=5)
        pose,item,_,q,_ = plan.call_args.args
        self.assertIs(type(pose),PickPose)
        self.assertAlmostEqual(pose.z,-.1005)
        np.testing.assert_allclose(pose.center,item["center_m"])
        np.testing.assert_array_equal(q,self.q)
        self.pick.poll(newer,self.rgb,self.now)
        self.assertFalse(self.pick.can_confirm)
        self.assertFalse(self.pick.reviewed)
        self.link.apply.assert_not_called()
        self.link.retarget.assert_not_called()
        lower = Station.parse("407.7 -53.1 -100.5 0")
        self.assertAlmostEqual(lower.z,-.1005)
        with self.assertRaisesRegex(ValueError,"实测工位"):
            lower.agrees(self.cube)

    def test_feedback_gap_displays_only_object_goals(self):
        self.link.snapshot.return_value = (None,"等待编码器")
        scene = dict(self.scene,payload={})
        req = dict(question="夹起黄色方块",answer=dict(pick_request=asdict(self.decision)),
                   started=self.now-1,semantics=scene)
        self.pick.propose(req,scene,self.now)
        self.assertEqual(self.pick.state,"preview")
        self.assertIsNone(self.pick.route)
        self.assertIsNone(self.pick.future)
        self.assertEqual(self.pick.waypoints.shape[1],3)
        self.assertFalse(self.pick.can_confirm)
        self.link.apply.assert_not_called()
        self.pick.cancel()
        self.assertIsNone(self.pick.waypoints)

    def test_review_replans_same_pick_then_requires_distinct_click(self):
        self.propose(False)
        p = self.pick
        token = p.token
        ui = Mock()
        ChatWindow.update_actions(ui,p,False,True)
        self.assertIsNone(ui.pick_token)
        ui.apply_button.configure.assert_called_once_with(state="disabled",text="仅预览 · 视觉估计")
        self.assertIn("/工位",p.survey("",self.now))
        for phrase in ("直接执行","执行！","/apply"):
            self.assertIn("仅供预览",p.execution_hint(phrase))
        self.assertIsNone(p.execution_hint("停止"))
        self.assertEqual(p.token,token)
        with patch("real_pick.plan_route",return_value=replace(self.route,checker=copy(self.route.checker))) as plan:
            p.review_preview(token,"350，-18，-90，-15°",self.scene,self.now)
            p.future.result(timeout=5)
            station,item,decision,q,_ = plan.call_args.args
            self.assertEqual(station,self.point)
            self.assertEqual(item["instance_id"],self.cube["instance_id"])
            self.assertEqual(decision,self.decision)
            np.testing.assert_array_equal(q,self.q)
            self.assertIsNone(p.route)
            with self.assertRaises(ValueError):
                p.review_preview(token,"350 -18 -90 -15",self.scene,self.now)
            plan.assert_called_once()
        self.assertIn("待确认",p.poll(self.scene,self.rgb,self.now))
        self.assertFalse(p.can_confirm)
        ChatWindow.update_actions(ui,p,True,True)
        self.assertEqual(ui.apply_button.configure.call_args.kwargs["state"],"disabled")
        scene,t = self.warm()
        self.assertTrue(p.can_confirm)
        ChatWindow.update_actions(ui,p,True,True)
        ui.apply_button.configure.assert_called_with(state="normal",text="执行 · 到方块上方并张开")
        self.assertIn(p.button,p.execution_hint("直接执行"))
        with self.assertRaises(ValueError):
            p.confirm(token,scene,self.rgb,t)
        self.link.apply.assert_not_called()
        self.link.retarget.assert_not_called()
        self.assertNotEqual(token,ui.pick_token)
        p.confirm(ui.pick_token,scene,self.rgb,t)
        self.link.apply.assert_called_once()
        self.assertFalse(p.can_confirm)

    def test_review_rejects_stale_inputs_and_does_not_save_a_station(self):
        p = self.pick
        other = dict(self.scene,objects=[dict(self.cube,generation=999)])
        for scene,dt,offset,error in [(self.scene,46,0,"过期"),(self.scene,1,0,"画面过期"),
                                      (other,0,0,"重新注册"),(self.scene,0,.03,"起点已改变")]:
            with self.subTest(error=error):
                self.link.snapshot.return_value = (self.q,"ready")
                self.propose(False)
                self.link.snapshot.return_value = (self.q+offset,"ready")
                with self.assertRaisesRegex(ValueError,error):
                    p.review_preview(p.token,"350 -18 -90 -15",scene,self.now+dt)
                self.assertEqual(p.state,"idle")
                self.assertIsNone(p.station)
                self.assertIsNone(p.route)
        self.link.apply.assert_not_called()
        self.link.retarget.assert_not_called()

    def test_review_supports_correction_but_cannot_resurrect_an_old_preview(self):
        self.propose(False)
        p = self.pick
        token = p.token
        for text in ("","直接执行","350 -18 -90","350 -18 -90 nan"):
            with self.assertRaises(ValueError):
                p.review_preview(token,text,self.scene,self.now)
            self.assertEqual(p.state,"preview")
            self.assertFalse(p.can_confirm)
        self.assertIn("过期",p.poll(None,None,self.now+46))
        self.assertIn("没有有效",p.execution_hint("直接执行"))
        self.assertIsNone(p.execution_hint("/apply"))
        self.propose(False)
        with self.assertRaises(ValueError):
            p.review_preview(token,"350 -18 -90 -15",self.scene,self.now)
        self.assertEqual(p.state,"preview")
        with self.assertRaisesRegex(ValueError,"实测工位"):
            p.review_preview(p.token,"500 -18 -90 -15",self.scene,self.now)
        self.assertIsNone(p.station)
        self.assertFalse(p.pending)
        self.link.apply.assert_not_called()
        self.link.retarget.assert_not_called()

    def test_manual_confirm_only_once_and_loss_stops(self):
        self.propose()
        scene,t = self.warm()
        ui = Mock()
        ChatWindow.update_actions(ui,self.pick,True,True)
        ui.apply_button.configure.assert_called_once_with(state="normal",text="执行 · 到方块上方并张开")
        self.assertEqual(ui.pick_token,self.pick.token)
        self.assertIn("到方块上方并张开",self.pick.execution_hint("直接执行"))
        self.link.apply.assert_not_called()
        token = self.pick.token
        self.pick.confirm(token,scene,self.rgb,t)
        self.link.apply.assert_called_once()
        np.testing.assert_array_equal(self.link.apply.call_args.args[0],self.q)
        with self.assertRaises(ValueError):
            self.pick.confirm(token,scene,self.rgb,t)
        self.link.mode = 2
        self.link.goal = self.q.copy()
        self.pick.poll(scene,self.rgb,t+.04)
        self.link.retarget.assert_called_once()
        self.pick.poll(None,None,t+.05)
        message = self.pick.poll(None,None,t+2.5)
        self.assertIn("丢失",message)
        self.link.hold.assert_called_once()
        self.assertFalse(self.pick.occupied)
        self.assertEqual(self.link.retarget.call_count,1)

    def test_reviewed_approach_slows_instead_of_freezing_at_three_mm(self):
        self.propose()
        scene,now = self.warm()
        p = self.pick
        p.confirm(p.token,scene,self.rgb,now)
        self.link.mode = 2
        self.link.goal = self.q.copy()
        p.elapsed = p.segment.duration*.5
        p.command = p.segment.at(p.elapsed)
        q = p.command.copy()
        q[2] += np.deg2rad(.36)
        self.assertFalse(p._within(q,p.command))
        elapsed = p.elapsed
        p._follow(q,now+.04)
        self.assertGreater(p.elapsed,elapsed)
        self.assertEqual(p.tracking["controller"],"path_mpc")
        self.assertGreater(p.tracking["command_mm"],2.5)
        self.assertAlmostEqual(self.link.retarget.call_args.kwargs["approach_dt"],.04)
        np.testing.assert_allclose(p.command,p.segment.at(p.elapsed))
        self.assertLess(p.command[6],q[6])
        # Reaching the end must still wait for the open gripper and a separate
        # operator click before any descent, even with an ideal arm packet.
        p.command = p.segment.q[-1].copy()
        p.elapsed = p.segment.duration
        late = p.command.copy()
        late[6] += np.deg2rad(3.5)
        for t in (.1,.4):
            self.assertIsNone(p._follow(late,now+t))
        self.assertTrue(p.tracking["catching_up"])
        self.assertIsNone(p._follow(p.command,now+.5))
        self.assertIn("下探",p._follow(p.command,now+.8))
        self.assertTrue(p.pending)
        self.assertEqual(self.link.retarget.call_count,1)
        self.link.apply.assert_called_once()

    def test_expired_observation_or_moved_arm_invalidates_review(self):
        self.propose()
        scene,t = self.warm()
        self.link.snapshot.return_value = (self.q+.1,"changed")
        with self.assertRaises(ValueError):
            self.pick.confirm(self.pick.token,scene,self.rgb,t)
        self.link.apply.assert_not_called()
        self.assertIn("过期",self.pick.poll(None,None,t+46))
        self.assertFalse(self.pick.pending)

    def test_late_background_result_cannot_restore_cancelled_target(self):
        self.propose()
        old = self.pick.token
        self.pick.cancel()
        self.assertIsNone(self.pick.poll(self.scene,self.rgb,self.now+.1))
        with self.assertRaises(ValueError):
            self.pick.confirm(old,self.scene,self.rgb,self.now)
        self.link.apply.assert_not_called()

    def prepare_close(self, loaded):
        self.propose()
        p = self.pick
        p.index = next(i for i,s in enumerate(self.route.segments) if s.name=="close")
        p.command = p.segment.q[-1].copy()
        p.elapsed = p.segment.duration
        p.started = self.now-p.elapsed
        p.tick = self.now-.04
        p.contact_since = p.settled = None
        p.engaged = True
        p.state = "following"
        p.evidence = Mock(details={"jaw_iou":.32},rises=0,last_good=self.now)
        p.evidence.observe.return_value = True
        self.link.mode = 2
        self.link.goal = p.command.copy()
        q = p.command.copy()
        if loaded:
            q[6] = np.deg2rad(-40)
        self.link.gripper_window.side_effect = lambda t: packets(
            t,angle=np.rad2deg(q[6]),load=.95 if loaded else .0)
        self.link.snapshot.return_value = (q,"ok")
        return q

    def test_close_squeeze_holds_fifteen_degrees_past_contact(self):
        self.propose()
        p = self.pick
        p.index = next(i for i,s in enumerate(self.route.segments) if s.name=="close")
        p.engaged = True
        p.evidence = Mock(last_good=self.now)
        p.command = p.segment.q[-1].copy()
        p._advance(p.command.copy(),self.now,None)
        self.assertAlmostEqual(np.rad2deg(p.hold_ref-p.command[6]),15.,places=6)
        self.assertEqual(p.segment.name,"proof")

    def test_empty_close_terminates_without_lift(self):
        self.prepare_close(False)
        self.assertIsNone(self.pick.poll(self.scene,self.rgb,self.now))
        message = self.pick.poll(self.scene,self.rgb,self.now+3.2)
        self.assertIn("未试提",message)
        self.link.hold.assert_called_once()
        self.link.retarget.assert_not_called()
        self.assertFalse(self.pick.pending)

    def test_contact_only_arms_proof_and_failed_proof_prevents_lift(self):
        self.prepare_close(True)
        p = self.pick
        self.assertIsNone(p.poll(self.scene,self.rgb,self.now))
        self.assertIn("试提",p.poll(self.scene,self.rgb,self.now+.3))
        self.assertTrue(p.pending)
        self.assertEqual(p.segment.name,"proof")
        self.link.retarget.assert_not_called()
        p.evidence.count = 8
        p.evidence.last_good = self.now+.5
        p.confirm(p.token,self.scene,self.rgb,self.now+.6)
        # Endpoint fixture with no observed cube rise. Encoder motion alone must fail.
        p.command = p.segment.q[-1].copy()
        p.elapsed = p.segment.duration
        self.link.snapshot.return_value = (np.r_[p.command[:6],p.grip],"ok")
        t = p.started+p.elapsed
        self.assertIsNone(p.poll(self.scene,self.rgb,t))
        self.assertIn("未见连续随动",p.poll(self.scene,self.rgb,t+3.2))
        self.assertFalse(p.pending)
        self.link.retarget.assert_not_called()
        self.link.hold.assert_called_once()

    def test_operator_gate_between_every_pair_of_phases(self):
        self.propose()
        p = self.pick
        p.evidence = Mock(details={"jaw_iou":.35,"tcp_rise_mm":0.},last_good=self.now,
                          count=10,rises=5,beats=0)
        p.evidence.observe.return_value = True
        self.link.mode = 2
        self.link.gripper_window.side_effect = packets
        t = self.now+1.
        for i,s in enumerate(self.route.segments):
            self.assertTrue(p.pending)
            self.assertEqual(i,p.index)
            p.evidence.last_good = t-.1
            token = p.token
            p.confirm(token,self.scene,self.rgb,t)
            self.link.goal = p.command.copy()
            p._follow(self.link.snapshot.return_value[0],t+.025)
            self.assertEqual(p.state,"following")
            # Supply a reviewed endpoint packet in isolation. No simulated plant.
            q = s.q[-1].copy()
            if s.name in ("close","proof","lift","lower"):
                q[6] = np.deg2rad(-40.)
            p.command = s.q[-1].copy()
            self.link.snapshot.return_value = (q,"ok")
            t += s.duration+.4
            p._advance(q,t,None)
            with self.assertRaises(ValueError):
                p.confirm(token,self.scene,self.rgb,t+.02)
            t += .4
        self.assertFalse(p.pending)
        self.assertEqual(p.state,"idle")
        self.assertEqual(self.link.retarget.call_count,len(self.route.segments))
        self.link.apply.assert_called_once()

    def test_carried_proxy_exists_only_with_fresh_corroboration(self):
        obj = CubeEvidence(self.cube,self.scene,self.point)
        obj.count,obj.last_good,obj.last = 5,self.now,self.now
        obj.details["jaw_iou"] = .3
        obj.center = obj.tip = np.array([230.,385.])
        obj.joints = next(s for s in self.route.segments if s.name=="close").q[-1]
        obj.tcp = tcp_from_encoders(obj.joints)[:3,3]
        obj.anchor_contact()
        sample = {"objects":[],"control_valid":False}
        lift = next(s for s in self.route.segments if s.name=="lift").q[-1]
        self.assertIs(obj.display(sample,lift,self.now),sample)
        obj.carried = True
        shown = obj.display(sample,lift,self.now+.1)["objects"][0]
        self.assertAlmostEqual(shown["center_m"][2]-self.point.center[2],.124,places=4)
        self.assertTrue(shown["display_only"])
        self.assertFalse(shown["control_valid"])
        self.assertIs(obj.display(sample,lift,self.now+.51),sample)
        self.assertEqual(sample["objects"],[])


class Signals(unittest.TestCase):
    def setUp(self):
        for name in ("ENFORCE_SURVEYED_STATION","ENFORCE_STALL_STOP",
                     "ENFORCE_VISION_PAIRING","ENFORCE_COLLISION_AND_LIMITS",
                     "REQUIRE_PHASE_CONFIRM"):
            patcher = patch.object(protections,name,True)
            patcher.start()
            self.addCleanup(patcher.stop)

    def test_closure_requires_multiple_independent_signals(self):
        now = 22.
        good = load_stats(packets(now),now)
        self.assertTrue(contact_candidate(good,38.2,40))
        for samples in (packets(now,-.8),packets(now,load=.1),packets(now,speed=.2),packets(now,-38.3)):
            self.assertFalse(contact_candidate(load_stats(samples,now),38.2,40))
        noise = packets(now,load=.1)
        noise[-1] = (noise[-1][0],-.7,2.54,0.)
        self.assertFalse(contact_candidate(load_stats(noise,now),38.2,40))
        for samples in (packets(now,load=9.),packets(now-1),packets(now)[:4],
                        packets(now)[:10]+packets(now)[45:],packets(now,load=float("nan"))):
            with self.assertRaises(ValueError):
                load_stats(samples,now)

    def test_partial_pixel_support_is_not_a_prediction(self):
        image = np.zeros((180,180,3),np.uint8)
        image[55:105,50:62,:2] = 200
        image[97:105,50:100,:2] = 200
        box = np.array([50.,55.,100.,105.])
        self.assertIsNone(yellow_roi(image,box,2500))
        np.testing.assert_allclose(yellow_roi(image,box,2500,partial_size=np.array([50,50])),box)
        self.assertIsNone(yellow_roi(np.zeros_like(image),box,2500,partial_size=np.array([50,50])))

    def test_repeated_images_do_not_confirm_lift(self):
        scene = dict(cube_view=dict(boxes=[[50,55,50,50]]),objects=[],fixed_reference=True,
                     reference_reason="optical_table_pnp",timestamp_monotonic=0.)
        evidence = CubeEvidence({},scene,None)
        def observe(t,dy,rise):
            image = np.zeros((180,180,3),np.uint8)
            image[55+dy:105+dy,50:100,:2] = 200
            scene.update(timestamp_monotonic=t,payload=dict(tcp_px=[75,80-rise],
                         tcp_m=[.35,0,-.06+rise/1000],age_ms=3,jaw_xyxy=[40,43-rise,110,115-rise]))
            return evidence.observe(scene,image,t+.1,"proof")
        for t in [.1,.3,.5]:
            self.assertTrue(observe(t,0,0))
        evidence.anchor_contact()
        for _ in range(5):
            self.assertTrue(observe(.7,-20,20))
        self.assertEqual(evidence.rises,1)
        self.assertTrue(observe(.9,-20,20))
        self.assertTrue(observe(1.1,-21,21))
        self.assertEqual(evidence.rises,3)
        with self.assertRaisesRegex(ValueError,"滑动"):
            observe(1.3,0,22)
