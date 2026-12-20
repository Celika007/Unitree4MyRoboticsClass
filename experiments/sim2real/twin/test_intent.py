"""Identity, conditional triggers and delayed language replies. No model or hardware required."""
from dataclasses import asdict
import json
from queue import Queue
import unittest
from unittest.mock import Mock

import numpy as np

from .dialogue import Dialogue, confirmed, interpret, unchanged
from .events import Victory
from .language import Decision, Identity, Qwen, parse
from .params import resolve, validate_params
from .registration import Request, catalog
from .semantics import (choose_controls, controller_from_language, explicit_controller,
                        extract_params, verify, verify_controls, veto)
from .simulator import desk


def scene(index=1,x=.35):
    return dict(fixed_reference=True,timestamp=1.,states={"I1":{}},objects=[
        dict(id="I1",candidate="yellow_cube",generation=index,center_m=[x,0.,-.065],
             bbox_xyxy=[21,30,71,80],visibility="high",measured=True,held=False)])


class SemanticTests(unittest.TestCase):
    def setUp(self):
        self.who = Identity("I1","yellow_cube",200.,1)
        self.keys = (("I1",1),)
        self.grasp = Decision("hold","I1",cycles=2)
        self.rgb = np.zeros((96,96,3),np.uint8)

    def test_closed_schema(self):
        base = asdict(self.grasp)
        self.assertEqual(parse(json.dumps(base),["I1"]),self.grasp)
        for issue in ({"action":"drop"},{"instance_id":"I8"},{"cycles":True},{"axis":"j1"},
                      {"cycles":-1},{"cycles":5},{"task":"above"},{"question":"go?"},
                      {"task":"ask","question":"哪个？"},{"task":"none"},{"trigger":"later"}):
            with self.subTest(issue=issue), self.assertRaises(ValueError):
                parse(json.dumps({**base,**issue}),["I1"])
        with self.assertRaises(ValueError):
            parse('{"task":"none",'+json.dumps(base)[1:],["I1"])
        ask = Decision("ask",question="要操作哪个物体？")
        self.assertEqual(parse(json.dumps(asdict(ask)),[]),ask)

    def test_controller_params_schema_is_bounded_and_backward_compatible(self):
        # Old six-field payloads remain accepted with defaults filled in.
        base = {k: v for k, v in asdict(self.grasp).items() if k not in ("controller", "params")}
        self.assertEqual(parse(json.dumps(base), ["I1"]), self.grasp)
        routed = Decision("above", "I1", controller="mppi",
                          params={"horizon": 8, "control_hz": 30, "samples": 128, "temperature": 0.4})
        self.assertEqual(parse(json.dumps(asdict(routed)), ["I1"]), routed)
        self.assertEqual(resolve("auto", {})["name"], "mpc")
        self.assertEqual(resolve("mppi", {"horizon": 8})["samples"], 64)
        for controller, params in (
                ("bad", {}), ("auto", {"samples": 128}), ("mpc", {"temperature": 1.}),
                ("mpc", {"horizon": 4}), ("mpc", {"horizon": 12, "control_hz": 40}),
                ("mppi", {"horizon": 24}), ("mppi", {"samples": 16}),
                ("mppi", {"control_hz": 30.}), ("mpc", {"horizon": True}),
                ("mpc", {"unknown": 1})):
            with self.subTest(controller=controller, params=params), self.assertRaises(ValueError):
                validate_params(controller, params)
        with self.assertRaises(ValueError):
            Decision("ask", question="要操作哪个物体？", controller="mppi")
        with self.assertRaises(ValueError):
            Decision("hold", "I1", params={"samples": 128})

    def test_controller_language_rules_and_verification(self):
        self.assertEqual(controller_from_language("快而不精地动态追踪"), "mppi")
        self.assertEqual(controller_from_language("慢而精的静态抓取"), "mpc")
        self.assertEqual(controller_from_language("用Mppi快速对准"), "mppi")
        self.assertEqual(controller_from_language("把黄色小方块拿起来晃两下"), None)
        self.assertEqual(extract_params("把 MPC 预测窗口设为 16 步，控制频率设为 30 Hz"),
                         {"horizon": 16, "control_hz": 30})
        self.assertEqual(extract_params("MPPI 采样 256，窗口长一点"), {"horizon": 20, "samples": 256})
        self.assertEqual(extract_params("频率高一点，采样少一点"),
                         {"control_hz": 30, "samples": 64})
        slots = {"controller": 2, "horizon": 4, "rate": 4, "samples": 3}
        self.assertEqual(choose_controls("用 MPPI 快速对准，控制频率 30 Hz", slots),
                         ("mppi", {"control_hz": 30}))
        self.assertEqual(choose_controls("把黄色方块拿起来", slots), ("auto", {}))
        self.assertEqual(choose_controls("用 MPC 慢而精地抓取，窗口设为 16 步", slots),
                         ("mpc", {"horizon": 16}))
        self.assertEqual(choose_controls("算得快一点，对准黄色方块", slots),
                         ("mppi", {"control_hz": 30}))
        self.assertEqual(choose_controls("用MPPI快速对准，请自行选择合适控制频率",
                                         {"controller": 2, "rate": 3, "horizon": 1, "samples": 2}),
                         ("mppi", {"horizon": 10, "control_hz": 30, "samples": 64}))
        self.assertEqual(resolve("mpc", {"control_hz": 30})["horizon"], 18)
        decision = Decision("above", "I1", controller="mppi", params={"control_hz": 30})
        self.assertIsNone(verify_controls("用 MPPI 快速对准，控制频率 30 Hz", decision))
        self.assertIsNotNone(verify_controls("用 MPC 对准，控制频率 30 Hz", decision))
        self.assertIsNotNone(verify_controls("用 MPPI 快速对准，控制频率 20 Hz", decision))
        self.assertIsNotNone(verify_controls("快而不精地动态追踪", Decision("above", "I1")))

    def test_unrepresented_and_conflicting_goals(self):
        ids = [self.who,Identity("I2","cardboard_box",90.,1)]
        for text in ("别碰积木","把盒子里的东西取出来","推动纸箱","描述一下黄色方块","等我点头再去拿"):
            self.assertIsNotNone(veto(text,ids))
        self.assertIsNotNone(verify("把爪尖朝下停在黄色积木上方",Decision("hold","I1"),self.who))
        self.assertIsNotNone(verify("黄积木晃三次",self.grasp,self.who))
        self.assertIsNotNone(verify("看到我比V再把方块晃两次",self.grasp,self.who))
        self.assertIsNone(verify("把黄色小方块拿起来晃两下",self.grasp,self.who))

    def test_ambiguity_and_unrecognized_identity(self):
        model = Mock()
        model.identify.return_value = "cardboard_box"
        self.assertEqual(confirmed(model,self.rgb,scene()),[])
        model.identify.reset_mock()
        s = scene()
        s["objects"][0]["held"] = True
        self.assertFalse(confirmed(model,self.rgb,s))
        model.identify.assert_not_called()
        self.assertEqual(interpret(model,"把它拿起来",self.rgb,[]).task,"none")
        model.decide.return_value = Decision("hold","I1")
        interpret(model,"把它拿起来",self.rgb,[self.who,Identity("I2","cardboard_box",8.,1)],reply="I1")
        self.assertEqual(model.decide.call_args[0][2],[self.who])

    def test_one_way_veto_never_calls_model_to_grant_motion(self):
        model = Qwen.__new__(Qwen)
        model.size = "4b"
        model._slots = Mock(side_effect=AssertionError())
        self.assertEqual(model.decide("不要碰那个方块",self.rgb,[self.who]),Decision("none"))
        self.assertEqual(model.decide("拿出盒子里面的物品",self.rgb,[self.who]),Decision("none"))

    def test_delayed_identity_rejected_and_cache_does_not_flood(self):
        self.assertFalse(unchanged(scene(),scene(2)))
        self.assertFalse(unchanged(scene(),scene(x=.39)))
        dialog = Dialogue("4b",record=False)
        dialog.model = Mock(requests=Queue(),responses=Queue())
        dialog.ready = True
        dialog.tick(self.rgb,scene(),read_terminal=False)
        self.assertEqual(dialog.model.requests.get()["kind"],"bind")
        dialog.model.responses.put(("result",[self.who]))
        dialog.tick(self.rgb,scene(2),read_terminal=False)
        self.assertFalse(dialog.identities)
        self.assertEqual(dialog.model.requests.get()["kind"],"bind")
        dialog.model.responses.put(("result",[Identity("I1","yellow_cube",3.,2)]))
        for _ in range(10):
            dialog.tick(self.rgb,scene(2),read_terminal=False)
        self.assertTrue(dialog.model.requests.empty())
        dialog.command("拿起它",scene(2))
        dialog.tick(self.rgb,scene(2),read_terminal=False)
        self.assertEqual(dialog.model.requests.get()["kind"],"intent")
        dialog.command("/取消",scene(2))
        dialog.model.responses.put(("result",self.grasp))
        dialog.tick(self.rgb,scene(2),read_terminal=False)
        self.assertIsNone(dialog.inflight)
        self.assertIsNone(dialog.pending)

    def test_trigger_single_consumption_and_binding(self):
        request = Request(Decision("present","I1",trigger="victory"),self.keys,"测试")
        registry = Mock(keys=self.keys,labels={"I1":"yellow_cube"},identities=[self.who])
        cue = Victory(request,registry,lambda frame:("Victory",.93))
        self.assertFalse(cue.consume(request))
        self.assertFalse(cue.observe(self.rgb,.1,"gesture"))
        self.assertFalse(cue.observe(self.rgb,.1,"repeat"))
        self.assertFalse(cue.observe(self.rgb,.24,"gesture"))
        self.assertTrue(cue.observe(self.rgb,.39,"gesture"))
        self.assertTrue(cue.consume(request))
        self.assertFalse(cue.consume(request))
        cue = Victory(request,registry,lambda frame:("Victory",.95))
        registry.keys = (("I1",2),)
        with self.assertRaises(ValueError):
            cue.observe(self.rgb,.1,"gesture")

    def test_catalog_is_not_oracle_pose(self):
        inventory = catalog(desk())
        for obj in inventory.values():
            self.assertEqual(set(obj),{"code","candidate","size_m"})
        items = desk()
        items[-1]["id"] = "I1"
        with self.assertRaises(ValueError):
            catalog(items)
