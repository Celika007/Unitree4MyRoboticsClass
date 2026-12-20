"""The preview can copy measurements into a simulation but owns no real command port."""
from dataclasses import replace
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np

from .dialogue import unchanged
from .language import Decision, Identity
from .preview import ObservedEvent, Preview, arrangement, check_binding
from .registration import Request


class PreviewTests(unittest.TestCase):
    def setUp(self):
        self.rgb = np.zeros((40,50,3),np.uint8)
        self.detector = Mock(return_value=("Victory",.96))
        self.preview = Preview(viewer=False,gesture_factory=lambda:self.detector)
        self.addCleanup(self.preview.close)
        self.spawn = patch.object(self.preview,"launch").start()
        self.addCleanup(patch.stopall)
        self.table = SimpleNamespace(mat=SimpleNamespace(center=np.array([.41,.0]),yaw=.2),
                                     tracks={"I1":None},stamp=.0,
                                     camera=SimpleNamespace(K=np.diag([560,560,1]),
                                                            T_base_camera=np.eye(4),height=480))
        self.identities = [Identity("I1","yellow_cube",36.,4)]
        self.job = dict(scene=self.scene(0.),text="拿起黄色方块",identities=self.identities)
        self.dialogue = SimpleNamespace(cancelled=False,size="4b",resolved=None)

    def scene(self,t,gen=4):
        return dict(timestamp=t,fixed_reference=True,states={"I1":{}},objects=[
            dict(id="I1",candidate="yellow_cube",generation=gen,measured=True,held=False,
                 visibility="high",yaw_deg=2.,center_m=[.352,-.11,-.065],bbox_xyxy=[20,15,48,35])])

    def frame(self,t,gen=4,still=False):
        self.table.stamp = t
        self.preview.step(self.dialogue,self.rgb,dict(t=t,q=None),self.scene(t,gen),self.table,
                          still=still)
        self.dialogue.resolved = None

    def cue(self):
        self.dialogue.resolved = self.job,Decision("hold","I1",trigger="victory")

    def test_one_preview_copy_has_no_driver_or_image(self):
        self.dialogue.resolved = self.job,Decision("hold","I1")
        self.frame(.12)
        self.frame(.24)
        self.spawn.assert_called_once()
        data = self.spawn.call_args[0][0]
        self.assertEqual(data["items"][0]["id"],"I1")
        self.assertEqual(data["evidence"]["keys"],(("I1",4),))
        self.assertNotIn("rgb",data)
        self.assertNotIn("port",data)
        self.assertNotIn("start",data)

    def test_moved_or_predicted_or_stale_inventory_is_rejected(self):
        scene = self.scene(.12)
        with self.assertRaises(ValueError):
            arrangement(self.table,scene)
        self.table.stamp = .12
        scene["objects"][0]["yaw_deg"] = 58.
        self.assertFalse(unchanged(scene,self.job["scene"]))
        scene["objects"][0]["measured"] = False
        with self.assertRaises(ValueError):
            arrangement(self.table,scene)
        with self.assertRaises(ValueError):
            check_binding(self.scene(.2),[replace(self.identities[0],generation=5)],Decision("hold","I1"))
        self.cue()
        self.frame(.1)
        self.frame(.2,gen=5)
        self.assertIsNone(self.preview.waiting)
        self.spawn.assert_not_called()

    def test_cancel_and_end_of_recording_do_not_supply_a_gesture(self):
        self.cue()
        self.frame(.12)
        self.dialogue.cancelled = True
        self.frame(.24)
        self.dialogue.cancelled = False
        self.cue()
        self.frame(.36,still=True)
        self.assertIsNone(self.preview.waiting)
        self.detector.assert_not_called()
        self.spawn.assert_not_called()

    def test_cue_requires_new_frames_and_token_is_single_use(self):
        self.cue()
        self.frame(.01)
        self.frame(.10)
        self.frame(.23)
        self.spawn.assert_not_called()
        self.frame(.38)
        self.frame(.55)
        self.spawn.assert_called_once()
        self.detector.close.assert_called_once()
        task = self.spawn.call_args[0][0]
        req = Request(task["decision"],(("I1",1),),task["text"])
        receipt = ObservedEvent(req,task["observed"])
        self.assertTrue(receipt.consume(req))
        self.assertFalse(receipt.consume(req))
        invalid = [dict(sample,score=.43) for sample in task["observed"]]
        self.assertFalse(ObservedEvent(req,invalid).consume(req))
