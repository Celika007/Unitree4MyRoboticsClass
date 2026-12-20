"""High-only session, using packet and image metadata fixtures with no device access."""
from copy import copy
from dataclasses import replace
import unittest
from unittest.mock import Mock,patch

import numpy as np

import protections
from link import DT, HEADER, JOINT_CMD, JOINT_STATE, STATE_PREFIX, Link, command, read_state
from pick_evidence import matched_scene,request_hover
from pick_path import PickPose,plan_high_hover
from real_pick import RealPick, hover_start_text, tcp_gap
from task_policy import TaskPolicy
from twin.language import Decision
from twin.payload import tcp_from_encoders
from twin.path_mpc import LEAD_MM


class HighOnly(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.q = np.deg2rad([.3323,-.046,-.0095,-3.7634,-4.1376,.2569,-.7998])
        cls.item = dict(id="cube-17",instance_id="I1",generation=17,candidate="yellow_cube",
                        geometry="grid_base_pnp",size_m=[.05]*3,center_m=[.399,-.041,-.08],
                        yaw_deg=-5.2,fit_rms_vga_px=1.86,semantic_match=True,qwen_crop="yellow_cube")
        cls.scene = dict(objects=[cls.item],frame="z1_base",fixed_reference=True,
                         reference_reason="optical_table_pnp",geometry_source="mount_and_hole_pnp",
                         position_source="grid_base_pnp",timestamp_monotonic=9.98,
                         cube_view=dict(boxes=[[190,353,54,53]],points=6,corner_status="six_vertices"),
                         payload=dict(age_ms=3,mode=1,q_rad=cls.q.tolist()))
        cls.question = "高位对准黄色方块"
        cls.response = dict(question=cls.question,answer=dict(hover_request=cls.item["id"]),
                            semantics=cls.scene,started=9.)
        with patch("mujoco.mj_step",side_effect=AssertionError("static screening only")):
            cls.route = plan_high_hover(PickPose.camera_estimate(cls.item),cls.item,
                                        Decision("above","I1"),cls.q)

    def setUp(self):
        for name in ("ENFORCE_SURVEYED_STATION","ENFORCE_STALL_STOP",
                     "ENFORCE_VISION_PAIRING","ENFORCE_COLLISION_AND_LIMITS",
                     "REQUIRE_PHASE_CONFIRM"):
            patcher = patch.object(protections,name,True)
            patcher.start()
            self.addCleanup(patcher.stop)
        self.link = Mock(demo=False,port=object(),mode=1,goal=None)
        self.link.snapshot.return_value = self.q.copy(),"ok"
        self.link.limits = self.route.checker.model.actuator_ctrlrange.copy()
        self.pick = RealPick(self.link,Mock(),hover_only=True)
        self.addCleanup(self.pick.shutdown)
        self.image = object()

    def prepare(self):
        route = replace(self.route,checker=copy(self.route.checker))
        with patch("real_pick.plan_high_hover",return_value=route):
            self.pick.propose(self.response,self.scene,10.)
            self.pick.future.result(timeout=2.)
        self.pick.poll(self.scene,self.image,10.)
        self.assertTrue(self.pick.pending)
        self.assertFalse(self.pick.can_confirm)
        for t in (10.1,10.2,10.3):
            scene = dict(self.scene,timestamp_monotonic=t-.02)
            self.pick.poll(scene,self.image,t)
        self.assertTrue(self.pick.can_confirm)
        return scene

    def test_qwen_only_selects_instance(self):
        policy = TaskPolicy.__new__(TaskPolicy)
        context = dict(hover_only=True,mode="real_z1",controller="servo",scene_estimate=self.scene)
        with patch("scene_planner.choose",side_effect=lambda p,r,q,opts,*a:(opts[1],{})):
            answer,embedding,branch = policy.ask_task(None,self.question,context)
        self.assertEqual(answer["hover_request"],self.item["id"])
        self.assertEqual(policy.last_raw["tool"],"real_hover")
        self.assertIsNone(answer["plan"] or embedding or branch)
        for text in ("夹起黄色方块","把夹爪张开","沿 Z 轴上升 2 cm","高位对准黄色方块然后下降"):
            answer,_,_ = policy.ask_task(None,text,context)
            self.assertIsNone(answer["plan"])
            self.assertNotIn("hover_request",answer)

    def test_static_bounds(self):
        s, = self.route.segments
        self.assertEqual(s.name,"hover")
        np.testing.assert_allclose(s.xyz[-1],[.399,-.041,.120],atol=1.e-5)
        np.testing.assert_allclose(tcp_from_encoders(s.q[-1])[:3,3],s.xyz[-1],atol=1.e-5)
        self.assertTrue(np.all(s.q[:,6]==self.q[6]))
        self.assertGreater(self.route.min_finger_z,.080)
        folded = abs(s.q[:,2]-self.q[2])<=np.deg2rad(4.)
        np.testing.assert_allclose(s.q[folded,3],self.q[3])
        dt = np.diff(s.timing)
        self.assertLess(np.rad2deg(abs(np.diff(s.q,axis=0)/dt[:,None])).max(),6.001)
        self.assertLess((np.linalg.norm(np.diff(s.xyz,axis=0),axis=1)/dt).max(),.01201)

    def test_low_fingers_clear_finite_metal_edge_from_recorded_pose(self):
        # 19:02:30, after switching out of JOINTCTRL. The old global +80 mm
        # test rejected a clear pose before even inspecting the metal table.
        q = np.deg2rad([-.3573,26.9713,-11.1405,16.9774,-4.1339,.2512,-.8079])
        item = dict(self.item,center_m=[.38951,-.02449,-.07958],yaw_deg=-3.69)
        route = plan_high_hover(PickPose.camera_estimate(item),item,Decision("above","I1"),q)
        self.assertAlmostEqual(route.min_finger_z,.06532,places=4)
        self.assertGreater(route.stage.min_mm[1],75.)
        self.assertAlmostEqual(route.stage.xyz[-1,2],.120,places=5)
        np.testing.assert_array_equal(route.stage.q[:,6],q[6])
        self.assertGreater(min(route.checker.monitor(q)),7.)
        self.link.apply.assert_not_called()

    def test_block_top_relative_to_planned_fingers_not_base_origin(self):
        self.prepare()
        for z,allowed in ((-.019,True),(.095,False)):
            item = dict(self.item,center_m=[.399,-.041,z])
            scene = dict(self.scene,objects=[item],timestamp_monotonic=10.37+z)
            result = self.pick.poll(scene,self.image,scene["timestamp_monotonic"]+.02)
            if allowed:
                self.assertIsNone(result)
            else:
                self.assertIn("顶面",result)
                self.assertFalse(self.pick.can_confirm)
        self.link.apply.assert_not_called()

    def test_click_is_single_use_and_no_next_phase(self):
        scene = self.prepare()
        p = self.pick
        self.assertFalse(p.reviewed)
        for text in ("执行","/apply","直接执行"):
            self.assertIn("点击",p.execution_hint(text))
        self.link.apply.assert_not_called()
        token = p.token
        with self.assertRaises(ValueError):
            p.confirm(token-1,scene,self.image,10.31)
        p.confirm(token,scene,self.image,10.32)
        self.link.apply.assert_called_once()
        with self.assertRaises(ValueError):
            p.confirm(token,scene,self.image,10.33)
        self.link.mode = 2
        self.link.goal = self.q.copy()
        p.poll(scene,self.image,10.36)
        self.assertEqual(self.link.retarget.call_args.args[0][6],self.q[6])
        result = p._advance(p.segment.q[-1],10.32+p.segment.duration,None)
        self.assertIn("未下探",result)
        self.assertEqual(p.state,"idle")
        self.link.hold.assert_called_once()
        self.assertFalse(p.can_confirm)

    def test_no_contact_or_reused_target(self):
        with self.assertRaises(ValueError):
            self.pick.survey("399 -41 -90 0",10.)
        for q in ("不要高位对准黄色方块","高位对准快递盒","高位对准黄色方块并晃两下"):
            with self.assertRaises(ValueError):
                request_hover(q,self.item["id"],self.scene)
        with self.assertRaises(ValueError):
            self.pick.propose(dict(self.response,answer={"pick_request":{}}),self.scene,10.)
        self.prepare()
        other = dict(self.item,center_m=[.45,-.041,-.08])
        moved = dict(self.scene,objects=[other],timestamp_monotonic=10.38)
        self.assertIn("位置发生变化",self.pick.poll(moved,self.image,10.4))
        self.assertFalse(self.pick.can_confirm)
        self.link.apply.assert_not_called()

    def test_hover_tolerance_is_horizontal_and_does_not_retarget(self):
        self.prepare()
        target = self.pick.segment.q[-1].copy()
        within = dict(self.item,center_m=[.439,-.041,-.088],yaw_deg=22.)
        scene = dict(self.scene,objects=[within],timestamp_monotonic=10.38)
        self.assertIsNone(self.pick.poll(scene,self.image,10.4))
        self.assertTrue(self.pick.can_confirm)
        with self.assertRaisesRegex(ValueError,"位移"):
            matched_scene(self.item,scene,self.route.station,self.q)
        self.pick.confirm(self.pick.token,scene,self.image,10.41)
        np.testing.assert_array_equal(self.pick.segment.q[-1],target)
        self.link.mode,self.link.goal = 2,self.q
        beyond = dict(self.item,center_m=[.4391,-.041,-.08])
        changed = dict(scene,objects=[beyond],timestamp_monotonic=10.48)
        self.assertIn("40.1 mm",self.pick.poll(changed,self.image,10.5))
        self.link.hold.assert_called_once()
        self.link.retarget.assert_not_called()

    def test_loss_holds_and_never_restarts(self):
        scene = self.prepare()
        self.pick.confirm(self.pick.token,scene,self.image,10.31)
        self.link.mode,self.link.goal = 2,self.q
        self.pick.poll(None,None,10.4)
        self.assertIn("停止推进",self.pick.poll(None,None,12.5))
        self.pick.poll(scene,self.image,12.6)
        self.link.retarget.assert_not_called()
        self.link.hold.assert_called_once()

    def test_recorded_three_mm_lag_is_not_an_endpoint(self):
        # 17:51:49, absolute angles from the stalled Z1. Use the already
        # executed sample as reference, never send packets or step a plant.
        scene = self.prepare()
        p = self.pick
        p.confirm(p.token,scene,self.image,10.31)
        q = np.deg2rad([.2883,.9634,-.62,-2.9596,-4.1366,.2569,-.7998])
        ref = np.deg2rad([.2765,1.0644,-1.,-2.9963,-4.0985,.2552,-.7998])
        stage = replace(p.segment,q=np.vstack([ref,ref]),timing=np.array([0.,.2]))
        p.route = replace(p.route,stage=stage,checker=Mock())
        p.command = ref.copy()
        self.assertFalse(p._within(q,ref))
        p._approach_step(q,10.35,.04)
        self.assertTrue(0.<p.elapsed<.04)
        self.assertEqual(p.tracking["controller"],"path_mpc")
        self.assertAlmostEqual(p.elapsed,.04*p.tracking["rate"],places=5)
        self.assertAlmostEqual(p.tracking["remaining_mm"],
                               np.linalg.norm(stage.xyz[-1]-tcp_from_encoders(q)[:3,3])*1000,places=2)
        p.elapsed = stage.duration
        p._approach_step(q,10.6,.04)
        self.assertLess(p.command[2],ref[2])
        self.assertEqual(p.command[6],p.hover_opening)
        self.assertIsNone(p.settled)
        with self.assertRaisesRegex(ValueError,"跟随停滞"):
            p._approach_step(q,18.5,.04)

    def test_only_measured_endpoint_can_finish(self):
        scene = self.prepare()
        p = self.pick
        p.confirm(p.token,scene,self.image,10.31)
        p.elapsed = p.segment.duration
        q = p.segment.q[-1]
        p.command = q.copy()
        self.assertIsNone(p._approach_step(q,60.,.03))
        self.assertIn("已到高位",p._approach_step(q,60.3,.03))
        self.link.hold.assert_called_once()
        self.link.retarget.assert_not_called()

    def test_recorded_stall_slows_then_stops_if_no_motor_progress(self):
        # Last telemetry before 17:59:03. The old 4/4.8 mm gates deadlocked.
        scene = self.prepare()
        p = self.pick
        p.confirm(p.token,scene,self.image,10.31)
        q = np.deg2rad([.0226,5.157,-2.4684,-2.4116,-4.1417,.2549,-.8018])
        sent = np.deg2rad([-.0168,5.2404,-2.9635,-2.524,-4.027,.2467,-.8028])
        p.command,p.hover_opening,p.progress_q = sent.copy(),sent[6],q.copy()
        end = sent + np.deg2rad([0.,.08,-.04,0.,0.,0.,0.])
        stage = replace(p.segment,q=np.vstack([sent,end]),timing=np.array([0.,.2]))
        p.route = replace(p.route,stage=stage,checker=Mock())
        p._approach_step(q,10.35,.04)
        self.assertAlmostEqual(p.tracking["command_mm"],4.876,places=3)
        self.assertEqual(p.tracking["axis"],"J3")
        self.assertTrue(0.<p.elapsed<.04)
        self.assertLess(tcp_gap(q,p.command),LEAD_MM*.001)
        self.assertEqual(self.link.retarget.call_args.kwargs["hover_dt"],.04)
        with self.assertRaisesRegex(ValueError,"跟随停滞"):
            p._approach_step(q,18.5,.04)

    def lag_fixture(self):
        scene = self.prepare()
        p = self.pick
        p.confirm(p.token,scene,self.image,10.31)
        sent = np.deg2rad([-.1604,3.8448,-3.5136,-5.5238,-4.1104,.2511,-.8069])
        end = sent + np.deg2rad([0.,.5,-.5,0.,0.,0.,0.])
        xyz = np.array([tcp_from_encoders(x)[:3,3] for x in (sent,end)])
        stage = replace(p.segment,q=np.vstack([sent,end]),xyz=xyz,timing=np.array([0.,1.]))
        p.route = replace(p.route,stage=stage,checker=Mock())
        p.command,p.hover_opening,p.progress_q = sent.copy(),sent[6],sent.copy()
        self.link.mode,self.link.goal = 2,sent.copy()
        return p,sent

    def test_slow_encoder_recovers_after_three_seconds_without_reclick(self):
        p,sent = self.lag_fixture()
        token = p.token
        for i in range(90):
            q = sent.copy()
            q[2] += np.deg2rad(.64-.03*.04*i)
            p._follow(q,10.35+i*.04)
            if i==59:
                self.assertEqual(p.state,"following")
                self.assertEqual(p.token,token)
        self.assertFalse(p.tracking["catching_up"])
        self.assertGreater(p.elapsed,0.)
        self.assertEqual(p.token,token)
        self.assertEqual(p.state,"following")
        self.link.apply.assert_called_once()
        self.link.hold.assert_not_called()
        self.link.retarget.assert_called()
        self.assertTrue(all(x.args[0][6]==sent[6] for x in self.link.retarget.call_args_list))

    def test_other_joints_and_small_jitter_do_not_hide_j3_plateau(self):
        p,sent = self.lag_fixture()
        q = sent.copy()
        q[2] += np.deg2rad(.62)
        for i in range(50):
            q[1] = sent[1]-np.deg2rad(.22*(1-i/50))
            q[2] = sent[2]+np.deg2rad(.62+.004*(-1)**i)
            p._approach_step(q,10.35+i*.04,.04)
        with self.assertRaisesRegex(ValueError,"J3 连续"):
            p._approach_step(q,20.5,.04)

    def test_hard_error_still_holds_and_does_not_restart(self):
        p,sent = self.lag_fixture()
        q = sent.copy()
        q[2] += np.deg2rad(9.)
        self.link.snapshot.return_value = q,"ok"
        scene = dict(self.scene,timestamp_monotonic=10.35)
        result = p.poll(scene,self.image,10.36)
        self.assertIn("跟踪偏差过大",result)
        self.assertEqual(p.state,"idle")
        self.link.hold.assert_called_once()
        self.link.snapshot.return_value = sent,"ok"
        p.poll(scene,self.image,10.4)
        self.link.apply.assert_called_once()
        self.link.retarget.assert_not_called()

    def test_measured_jump_holds_then_replans_in_place(self):
        scene = self.prepare()
        p = self.pick
        p.confirm(p.token,scene,self.image,10.31)
        self.link.mode,self.link.goal = 2,self.q
        shifted = self.q.copy()
        shifted[2] -= np.deg2rad(5.)
        self.link.snapshot.return_value = shifted,"ok"
        p.route = replace(p.route,checker=Mock())
        msg = p.poll(scene,self.image,10.35)
        self.assertIn("跟踪偏差过大",msg)
        self.assertIn("从当前位置重规划",msg)
        self.link.hold.assert_called_once()
        self.assertFalse(p.engaged)
        self.assertIsNone(p.route)
        self.link.retarget.assert_not_called()
        with patch("real_pick.plan_high_hover",return_value=self.route) as plan:
            p.propose(self.response,scene,10.36)
            p.future.result(timeout=2.)
        np.testing.assert_array_equal(plan.call_args.args[3],shifted)
        self.link.apply.assert_called_once()

    def test_rebase_before_click_freezes_target(self):
        self.prepare()
        p = self.pick
        old = p.token
        shifted = self.q.copy()
        shifted[2] -= np.deg2rad(4.)
        self.assertAlmostEqual(tcp_gap(shifted,self.q)*1000,36.69,places=2)
        self.link.snapshot.return_value = shifted,"ok"
        item = dict(self.item,center_m=[.416,-.041,-.08])
        scene = dict(self.scene,objects=[item],timestamp_monotonic=10.38,
                     payload=dict(age_ms=2,mode=1,q_rad=shifted.tolist()))
        with patch("real_pick.plan_high_hover",return_value=self.route) as plan:
            self.assertIn("实测姿态",p.poll(scene,self.image,10.4))
            p.future.result(timeout=2.)
        self.assertEqual(plan.call_args.args[0],self.route.station)
        np.testing.assert_array_equal(plan.call_args.args[3],shifted)
        self.assertFalse(p.can_confirm)
        self.assertNotEqual(old,p.token)
        self.link.apply.assert_not_called()
        self.assertIn("36.7 mm",hover_start_text(dict(measured_deg=np.rad2deg(shifted),
            targets={"startFlat":{"target_deg":np.rad2deg(self.q)}})))

    def test_start_outside_40mm_does_not_use_old_route(self):
        scene = self.prepare()
        shifted = self.q.copy()
        shifted[2] -= np.deg2rad(5.)
        self.link.snapshot.return_value = shifted,"ok"
        self.assertIn("超过 40 mm",self.pick.poll(scene,self.image,10.34))
        self.assertFalse(self.pick.can_confirm)
        self.link.apply.assert_not_called()

    def test_recorded_command_lead_waits_before_next_increment(self):
        scene = self.prepare()
        p = self.pick
        p.confirm(p.token,scene,self.image,10.31)
        q = np.deg2rad([.15,2.87,-2.72,-2.7,-4.137,.257,-.8])
        p.command = np.deg2rad([.09,3.36,-3.47,-2.77,-4.,.25,-.8])
        # Push the lead past LEAD_MM while staying under the hard joint gap.
        p.command[2] -= np.deg2rad(3.)
        self.assertGreater(tcp_gap(q,p.command)*1000,LEAD_MM)
        self.assertLess(np.max(abs(p.command[:6]-q[:6]))*180/np.pi,8.)
        ref = p.command.copy()
        p.route = replace(p.route,stage=replace(p.segment,q=np.vstack([ref,ref]),timing=np.array([0.,.2])))
        p._approach_step(q,10.36,.04)
        self.assertEqual(p.elapsed,0.)
        np.testing.assert_array_equal(p.hover_correction,np.zeros(6))
        self.link.retarget.assert_not_called()


class HoverPacket(unittest.TestCase):
    def test_reviewed_approach_interpolates_opening_without_j7_velocity_command(self):
        link = Link(np.tile([-3.,3.],(7,1)),demo=True)
        link.demo = False
        q = np.zeros(7)
        link.heartbeat = 10.
        self.assertIsNone(link.update(q,2,10.))
        with patch("link.time.monotonic",return_value=10.):
            link.apply(q)
            goal = np.deg2rad([.001,0.,-.001,0.,0.,0.,-.08])
            with self.assertRaises(ValueError):
                link.retarget(goal,hover_dt=.04,approach_dt=.04)
            link.retarget(goal,approach_dt=.04)
        for i in range(1,12):
            packet = link.update(q,2,10.+i*DT)
            fields = JOINT_CMD.unpack_from(packet,7+6*JOINT_CMD.size)
            self.assertAlmostEqual(fields[2],goal[6]*min(1.,i/10),places=8)
            self.assertEqual(fields[0:2]+fields[3:],(0.,0.,0.,0.))
        self.assertIsNone(link.port)

    def test_position_speed_consistency_and_hold(self):
        limits = np.tile([-3.,3.],(7,1))
        link = Link(limits,demo=True)
        link.demo = False  # synchronous packet fixture, no socket or running thread
        q = np.zeros(7)
        link.heartbeat = 10.
        self.assertIsNone(link.update(q,1,10.))
        with patch("link.time.monotonic",return_value=10.):
            link.apply(q)
            self.assertEqual(link.update(q,1,10.),command(q,False))
            self.assertEqual(link.update(q,2,10.),command(q,True))
            goal = np.deg2rad([.0008,.0012,-.0016,0.,0.,0.,0.])
            with self.assertRaises(ValueError):
                link.retarget(goal+.001,hover_dt=.04)
            link.retarget(goal,hover_dt=.04)
        def motor(packet):
            return np.array([JOINT_CMD.unpack_from(packet,7+i*JOINT_CMD.size) for i in range(7)])
        for i in range(1,11):
            rows = motor(link.update(q,2,10.+i*DT))
            np.testing.assert_allclose(rows[:,2],goal*(i/10),atol=1.e-8)
            np.testing.assert_allclose(rows[:,1],goal/.04,atol=1.e-8)
            np.testing.assert_array_equal(rows[:,[0,3,4]],0.)
            self.assertLessEqual(abs(np.rad2deg(rows[:,1])).max(),4.0001)
        np.testing.assert_allclose(motor(link.update(q,2,10.05))[:,1],0.,atol=1.e-10)
        with patch("link.time.monotonic",return_value=10.05):
            link.retarget(-100*goal,hover_dt=.02)
        rows = motor(link.update(q,2,10.054))
        self.assertLessEqual(abs(np.rad2deg(rows[:,1])).max(),18.*DT+1.e-5)
        link.hold()
        self.assertEqual(link.update(q,2,10.06),command(q,True))
        self.assertIsNone(link.update(q,2,10.31))
        self.assertIsNone(link.goal)

    def test_arm_telemetry_keeps_existing_j7_reader(self):
        state = STATE_PREFIX.pack(HEADER,2)+b"".join(
            JOINT_STATE.pack(i,-i,0.,.01*i,22,0,0,22,0,0) for i in range(7))+bytes(48)
        q,mode,tau,speed = read_state(state,arm_telemetry=True)
        self.assertEqual(mode,2)
        self.assertEqual(tau,list(range(7)))
        self.assertEqual(speed[2],-2.)
        self.assertEqual(read_state(state,telemetry=True)[2:],(6.,-6.))
        np.testing.assert_allclose(q,np.arange(7)*.01)


class CameraPairing(unittest.TestCase):
    def test_wait_only_for_a_close_packet(self):
        link = Link(None,demo=True)
        link.demo = False
        link.measured = np.zeros(7)
        link.gripper_samples.append((9.925,link.measured,1,0.,0.))
        def late(_timeout):
            link.gripper_samples.append((10.015,link.measured,1,0.,0.))
            return True
        with patch("link.time.monotonic",return_value=10.015),patch.object(
                link.packet_ready,"wait",side_effect=late) as wait:
            self.assertIsNone(link.gripper_near(10.))
            self.assertAlmostEqual(link.camera_feedback(10.)["age_ms"],-15.)
            wait.assert_called_once()
        with patch("link.time.monotonic",return_value=11.1),patch.object(link.packet_ready,"wait") as wait:
            self.assertIsNone(link.camera_feedback(11.))
            wait.assert_not_called()
