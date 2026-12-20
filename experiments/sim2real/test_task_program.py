"""Task tree, fresh-scene and event invariants. These tests require no camera, GPU or user input."""
from contextlib import redirect_stderr
from copy import deepcopy
import io
import json
from pathlib import Path
import time
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from board_physics import BoardRollout, LAYOUT
from program_playback import preflight, Playback, same_scene
from robot_chat import parse_args
from scene_queries import scene_query
from scene_watch import SceneWatch
from task_policy import normalize_plan, sim_waypoints, TaskPolicy
from task_program import (check_language, compile_program, decode_tree, expand, grounded_objects,
                          make_watch, validate_tree)


LOG = Path(__file__).parent / "logs/chat-20261216-190405.jsonl"
FRAMES = {r["epoch"]:r["scene"] for r in map(json.loads,LOG.read_text().splitlines())
          if r["kind"]=="scene_input"}
Q = np.array([0.,1.45,-1.1,-.35,0.,0.,-.4])
CUBE, BOX, WAVE = ["pick","cube-2"], ["pick","parcel-2"], ["shake","y",2]
TRIGGER = ["gesture","Victory"]
OFFER = ["offer"]
SIM = "mujoco_simulated_feedback"


def world(epoch=12):
    scene = deepcopy(FRAMES[epoch])
    scene["timestamp_monotonic"] = time.monotonic()
    for obj in scene["objects"]:
        obj.update(qwen_crop=obj["candidate"],semantic_match=True)
    return scene


def watch_for(calls, label="Victory", score=.9):
    scene = world()
    program = validate_tree(calls,scene["objects"])
    spec = make_watch(program, scene["objects"], "测试")
    return SceneWatch(spec,0.,gesture_source=lambda rgb:(label,score))


class ProgramTests(unittest.TestCase):
    def setUp(self):
        self.scene = world()
        self.objects = self.scene["objects"]

    def test_arms_and_conditions_are_different_capabilities(self):
        policy = TaskPolicy.__new__(TaskPolicy)
        answer, _, _ = policy.ask_task(None,"如果我出剪刀手就拿快递盒递给我",
                                        {"mode":"real_z1","scene_estimate":self.scene})
        self.assertIsNone(answer["plan"])
        self.assertIsNone(policy.last_watch)
        self.assertIsNone(policy.last_program)
        answer, _, _ = policy.ask_task(None,"夹起方块再上移5厘米",
                                       {"mode":"real_z1","scene_estimate":self.scene})
        self.assertIsNone(answer["plan"])
        self.assertIsNone(policy.last_program)
        with self.assertRaises(ValueError):
            policy.ask_task(None,"",{"mode":"real_z1","resume_steps":[BOX,OFFER]})
        with redirect_stderr(io.StringIO()):
            for args in (["--real"],["--sim","--joint-diagnostics"]):
                with self.assertRaises(SystemExit):
                    parse_args(args+["--model","4b"])

    def test_long_move_is_split_only_after_unit_check_in_sim(self):
        output = {"skill":"move","segments":[{"axis":"z","direction":"positive","distance":20,"unit":"cm"}]}
        with self.assertRaises(ValueError):
            normalize_plan(output)
        task = normalize_plan(output,simulation=True)
        self.assertEqual(task["delta_cm"],[0,0,20])
        self.assertEqual(sim_waypoints(task)["steps_cm"],[[0,0,10],[0,0,10]])

    def test_repeat_is_bounded_and_keeps_trigger_single(self):
        tree = [TRIGGER,CUBE,["place"],["repeat",2]]
        program = validate_tree(tree,self.objects)
        self.assertEqual(program["event"],TRIGGER)
        self.assertEqual(program["steps"],[CUBE,["place"]]*2)
        self.assertEqual(expand([["repeat",2,[CUBE,["place"]]]]),program["steps"])
        for bad in ([["repeat",False,[CUBE]]],[["repeat",7,[CUBE]]],[CUBE,["repeat",2],["place"]],
                    [["repeat",6,[["repeat",5,[["pause",1]]]]]],[[1,"x"]],[]):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                expand(bad)

    def test_malformed_or_unexecutable_actions_reject_entire_program(self):
        for tree in ([TRIGGER], [["gesture","Snap"],BOX], [CUBE,TRIGGER],
                     [["pick","stale-4"]], [["absent","cube-2"],CUBE],
                     [CUBE,BOX], [WAVE], [CUBE,["shake","z",False]], [CUBE,["shake","z",2.5]],
                     [CUBE,["pause",float("nan")]], [CUBE,["pause",.001]],
                     [CUBE,["move","y",float("inf")]], [CUBE,["move","z",13]],
                     [CUBE,["move","j3",1]], [CUBE,["place","parcel-2"]],
                     [CUBE,OFFER,["place"]], [CUBE,["exec","forbidden"]], [["joint",1,45]]):
            with self.subTest(tree=tree), self.assertRaises(ValueError):
                validate_tree(tree,self.objects)
        with self.assertRaises(ValueError):
            decode_tree('not a plan')

    def test_quantity_direction_and_unknown_object_veto(self):
        move = ["move","z",20,"mm"]
        task = validate_tree([CUBE,move,["place"]],self.objects)
        self.assertEqual(task["steps"][1],["move","z",2])
        self.assertEqual(task["tree"][1],move)
        check_language("拿起方块，向上移动20毫米再放回去",task,self.scene)
        for text in ("拿起方块，向上移动20厘米再放回","拿起方块，向下移动20毫米再放回"):
            with self.assertRaises(ValueError):
                check_language(text,task,self.scene)
        program = validate_tree([CUBE,WAVE],self.objects)
        for question in ("不要拿起积木晃两下", "抓起纸盒晃两下", "拿起立方体上下晃两下",
                         "如果我比耶就拿起积木晃两下", "拿起方块晃三次", "拿起红色方块晃两次"):
            with self.subTest(question=question), self.assertRaises(ValueError):
                check_language(question,program,self.scene)

    def test_model_alternative_validated_whole_without_editing_a_step(self):
        choices = [(json.dumps([CUBE,["shake","y",3]]),1), (json.dumps([CUBE,WAVE]),5)]
        with patch("task_program.generate_calls",return_value=iter(choices)), \
                patch("task_program.route_program",return_value=(True,{})), \
                patch("task_program.choose",return_value=(("",True,None),{})):
            plan, trace = compile_program(None,None,"夹起方块晃两次",self.scene)
        self.assertIn("error",trace["attempts"][0])
        self.assertEqual(plan["steps"],[CUBE,["shake","auto",2]])

    def test_composition_matches_order_axes_counts_and_not_just_the_sum(self):
        text = "拿起积木，上下晃一下，接着左右晃两次，等待一秒，放回原处"
        calls = [CUBE,["shake","z",1],WAVE,["pause",1],["place"]]
        check_language(text, validate_tree(calls,self.objects),self.scene)
        for changes in ([WAVE,["shake","z",1]], [["shake","z",2],["shake","y",1]],
                        [["shake","x",1],WAVE], [["shake","z",1],WAVE,["pause",1]]):
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                check_language(text, validate_tree([CUBE,*changes,*calls[-2:]],self.objects), self.scene)
        repeated = [CUBE,WAVE,["place"],["repeat",2]]
        check_language("举起积木晃两下放回，这组重复两遍", validate_tree(repeated,self.objects), self.scene)

    def test_quantified_references_and_geometric_substitutions(self):
        bad = [
            ("拿起两个纸盒里比较大的那个", [BOX]),
            ("拿起三个物体中最小的那个", [CUBE]),
            ("拿起积木，沿着半径5厘米的圆转两圈", [CUBE,["move","y",5],WAVE]),
            ("拿起积木，沿着半径5厘米的圆转两圈", [CUBE,["move","x",5]]),
            ("拿起方块，向上移动三公分", [CUBE]),
            ("拿起方块，沿X轴负方向走两厘米再向下走4毫米",
             [CUBE,["move","x",2],["move","z",-.4]]),
            ("把方块拿起来放回原处，再拿起快递盒", [CUBE,["place"]]),
            ("把长方体拿起来", [BOX,["pause",1]]),
        ]
        for text,calls in bad:
            with self.subTest(text=text),self.assertRaises(ValueError):
                check_language(text,validate_tree(calls,self.objects),self.scene)
        check_language("拿起方块，沿X轴负方向走两厘米再向下走4毫米",
                       validate_tree([CUBE,["move","x",-2],["move","z",-.4]], self.objects), self.scene)
        check_language("要是纸盒从板子上消失了，把立方体提起来",
                       validate_tree([["absent","parcel-2"],CUBE],self.objects),self.scene)

    def test_unsupported_composite_does_not_fall_back_to_single_action(self):
        with patch("task_program.generate_calls",return_value=iter([('[["unsupported","未知动作"]]',1)])), \
                patch("task_program.route_program",return_value=(True,{})):
            plan,trace = compile_program(None,None,"方块飞到盒子里",self.scene)
        self.assertIn("error",plan)
        self.assertIn("error",trace["attempts"][0])

    def test_history_binds_only_current_identity(self):
        query = "把它拿起来"
        with self.assertRaises(ValueError):
            grounded_objects(None,query,self.scene,None,{})
        focus = dict(id="cube-2",candidate="yellow_cube",time=time.monotonic())
        self.assertEqual(grounded_objects(None,query,self.scene,focus,{})[0]["id"],focus["id"])
        focus["time"] -= 130
        with self.assertRaises(ValueError):
            grounded_objects(None,query,self.scene,focus,{})

    def test_recheck_counts_new_frame_only(self):
        q1 = scene_query("现在还有快递盒吗",{"scene_estimate":self.scene})
        self.assertIn("parcel-2",q1[0])
        q2 = scene_query("你再看看呢",{"scene_estimate":world(13),"scene_topic":q1[2]})
        self.assertIn("未检测到快递盒",q2[0])
        self.assertIn("cube-2",q2[0])
        self.assertNotIn("parcel-2",q2[0])


class TriggerTests(unittest.TestCase):
    def setUp(self):
        self.rgb = np.full((480,640,3),(20,60,200),np.uint8)
        self.watch = watch_for([TRIGGER,BOX,OFFER])

    def advance(self, watch, t, scene=None, rgb=None):
        return watch.advance(dict(scene or world(),timestamp_monotonic=t), self.rgb if rgb is None else rgb,t)

    def test_duplicate_stale_interrupted_and_wrong_labels_do_not_arm(self):
        for _ in range(8):
            self.assertFalse(self.advance(self.watch,.1))
        self.assertEqual(self.watch.frames,1)
        for w in (watch_for([TRIGGER,BOX],score=.64),watch_for([TRIGGER,BOX],label="Thumb_Up"),
                  watch_for([TRIGGER,BOX],score=float("nan"))):
            for k in range(8):
                self.assertFalse(self.advance(w,.1*k))
        with self.assertRaises(ValueError):
            self.watch.advance(dict(world(),timestamp_monotonic=.2), self.rgb,1.)
        with self.assertRaises(ValueError):
            self.advance(self.watch,.9)
        with self.assertRaises(ValueError):
            self.advance(self.watch,121.)

    def test_one_shot_and_same_effects_only(self):
        for t in (.1,.2,.3):
            self.assertFalse(self.advance(self.watch,t))
        self.assertTrue(self.advance(self.watch,.4))
        self.watch.checking = True
        self.assertFalse(self.advance(self.watch,.5))
        scene = world()
        self.watch.verify("测试",None,scene,validate_tree([BOX,OFFER],scene["objects"]))
        with self.assertRaises(ValueError):
            self.watch.verify("测试",None,scene,validate_tree([BOX],scene["objects"]))
        with self.assertRaises(ValueError):
            self.advance(self.watch,.6,world(13))
        scene["objects"][0]["id"] = "parcel-3"
        with self.assertRaises(ValueError):
            self.advance(self.watch,.7,scene)

    def test_occlusion_does_not_count_as_disappearance(self):
        watch = watch_for([["absent","parcel-2"],["above","cube-2"]])
        scene = world(13)
        for i in range(12):
            self.assertFalse(self.advance(watch,.1*i,scene,np.zeros_like(self.rgb)))
        self.assertEqual(watch.frames,0)
        for k in range(5):
            self.assertFalse(self.advance(watch,1.2+.2*k,scene))
        self.assertTrue(self.advance(watch,2.3,scene))
        watch.checking = True
        with self.assertRaises(ValueError):
            self.advance(watch,2.4,world())


class DynamicsTests(unittest.TestCase):
    def test_hardware_stale_world_moved_target_and_forged_steps(self):
        scene = world()
        objects = scene["objects"]
        program = validate_tree([CUBE,WAVE], objects)
        with self.assertRaises(ValueError):
            preflight(program,{"mode":"real_z1","scene_estimate":scene},Q,LAYOUT)
        with self.assertRaises(ValueError):
            Playback().propose(SimpleNamespace(demo=False,port=None),{},scene,0.)
        with self.assertRaises(ValueError):
            Playback().propose(SimpleNamespace(demo=True,port=object()),{},scene,0.)
        with self.assertRaises(ValueError):
            preflight(dict(program,steps=[BOX]),{"mode":SIM,"scene_estimate":scene},Q,LAYOUT)
        with self.assertRaises(ValueError):
            same_scene(objects,scene,scene["timestamp_monotonic"]+.6)
        changed = deepcopy(scene)
        changed["objects"][0]["center_m"][0] += .02
        with self.assertRaises(ValueError):
            same_scene(objects,changed,scene["timestamp_monotonic"])

    def test_real_free_cube_shake_and_preview_only(self):
        scene = world()
        program = validate_tree([CUBE,WAVE],scene["objects"])
        data = preflight(program,{"mode":SIM,"scene_estimate":scene},Q,LAYOUT)
        self.assertEqual(len(data["route"]["feasible"]),2)
        self.assertGreater(data["metrics"][0]["lift_mm"],60)
        self.assertEqual(data["metrics"][-1]["dual_contact_fraction"],1)
        self.assertEqual(len(data["metrics"][-1]["cycle_spans_mm"]),2)
        player = Playback()
        link = SimpleNamespace(demo=True, port=None, snapshot=lambda: (Q.copy(),"demo"))
        now = time.monotonic()
        scene["timestamp_monotonic"] = now
        response = dict(base=Q,recording=data,started=now)
        player.propose(link,response,scene,now)
        player.apply(link,scene)
        t = player.active["start"]
        np.testing.assert_allclose(player.sample(t)[0]["q"],Q)
        final,metrics = player.sample(t+data["seconds"]+1)
        self.assertIsNotNone(metrics)
        self.assertGreater(final["scene"]["objects"][1]["center_m"][2],.01)
        self.assertIsNone(player.sample(t+15)[1])
        player.clear()
        self.assertEqual(player.sample(t+16),(None,None))

    def test_simulated_reset_can_unfold_and_offer_without_releasing(self):
        sim = BoardRollout(world()["objects"],np.zeros(7))
        metrics = sim.execute([BOX,OFFER])
        self.assertLess(metrics[0]["initial_contact_cleared_s"],.3)
        self.assertLess(metrics[-1]["offer_error_mm"],40)
        self.assertEqual(sim.held,"parcel-2")
