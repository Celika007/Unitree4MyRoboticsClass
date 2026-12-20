"""Deterministic checks of visibility, grasp evidence and the planner boundary."""
from dataclasses import replace
import unittest
from unittest.mock import Mock

import numpy as np
from scipy.spatial.transform import Rotation

from .geometry import Camera, Fix, invert, transform
from .markers import Observation
from .mpc import gate
from .tracking import Gripper, Tracker, Visibility


class OcclusionTests(unittest.TestCase):
    def setUp(self):
        self.camera = Camera([[560,0,319.5],[0,560,239.5],[0,0,1]],np.zeros(5),
                             transform([.36,0,.6],Rotation.from_euler("x",np.pi)),640,480,"unit")
        self.pose = transform([.36,0,-.065])
        self.size = np.full(3,.05)
        self.box = self.camera.roi(self.pose,self.size)
        self.track = Tracker(self.camera,"I1",1,self.size)
        self.obs = Observation(Fix(self.pose,.3,8,8,False),self.box,ids=(5,),points=8)
        self.start = self.track.register(0.,self.obs,semantic_id="I1")
        self.grip = Gripper(transform([.36,0,-.042]),self.box,closed=True,dual_contact=True)

    def attach(self):
        state = self.track.update(.1,self.obs,self.grip)
        self.assertFalse(state.is_grasped)
        state = self.track.update(.2,self.obs,self.grip)
        self.assertTrue(state.is_grasped)
        np.testing.assert_allclose(state.grasp_offset_T,invert(self.grip.T_base_tcp) @ self.pose)
        self.assertIsNone(gate(self.start.key,{"I1":state},.2,require_grasp=True))
        return state

    def test_partial_severe_timeout_and_fresh_generation(self):
        self.assertEqual(self.start.visibility,Visibility.HIGH)
        partial = self.track.update(.1,Observation(roi=self.box))
        self.assertEqual(partial.visibility,Visibility.PARTIAL)
        weak = self.track.update(.2,Observation())
        self.assertEqual(weak.visibility,Visibility.SEVERE)
        self.assertEqual(gate(self.start.key,{"I1":weak},.2),"low_visibility")
        lost = self.track.update(.74,self.obs)
        self.assertEqual(lost.visibility,Visibility.LOST)
        self.assertIsNone(lost.T_base_object)
        self.assertIsNone(self.track.local_roi)
        frontend = Mock()
        with self.assertRaises(ValueError):
            self.track.observe(frontend,Mock(),.8)
        frontend.observe.assert_not_called()
        recovered = self.track.register(.91,self.obs,semantic_id="I1")
        self.assertEqual(recovered.generation,self.start.generation+1)
        self.assertEqual(gate(self.start.key,{"I1":recovered},.91),"instance_changed")

    def test_held_motion_composes_full_rigid_transform_and_checks_slip(self):
        bound = self.attach()
        tcp = transform([.367,.003,-.032],Rotation.from_euler("y",.12))
        grip = replace(self.grip,T_base_tcp=tcp)
        expected = tcp @ bound.grasp_offset_T
        predicted = self.track.update(.3,Observation(roi=self.camera.roi(expected,self.size)),grip)
        self.assertTrue(predicted.is_grasped)
        self.assertEqual(predicted.source,"fk_only")
        np.testing.assert_allclose(predicted.T_base_object,expected)
        displaced = Observation(roi=self.box+np.array([90,0,90,0]))
        for t in (.4,.5):
            state = self.track.update(t,displaced,grip)
            self.assertTrue(state.ask)
            self.assertIsNotNone(gate(bound.key,{"I1":state},t))
        lost = self.track.update(.6,displaced,grip)
        self.assertFalse(lost.is_grasped)
        self.assertIsNone(lost.grasp_offset_T)
        self.assertEqual(lost.alarm,"slip_or_release")

    def test_missing_feedback_breaks_held_constraint(self):
        self.attach()
        missing = self.track.update(.3,self.obs)
        self.assertEqual(missing.alarm,"missing_encoder")
        self.assertIsNone(missing.grasp_offset_T)
        self.assertIsNone(missing.roi)

    def test_explicit_release_detaches_without_reusing_grasp(self):
        self.attach()
        free = self.track.update(.3,self.obs,replace(self.grip,releasing=True,dual_contact=False))
        self.assertFalse(free.is_grasped)
        self.assertEqual(free.source,"pnp")
        self.assertEqual(gate(free.key,{"I1":free},.31,require_grasp=True),"not_grasped")

    def test_stationary_overlap_alone_cannot_confirm_grasp(self):
        grip = replace(self.grip,dual_contact=None)
        for t in (.1,.2,.3,.4,.5):
            state = self.track.update(t,self.obs,grip)
            self.assertFalse(state.is_grasped)
        self.assertTrue(state.ask)
        self.assertEqual(gate(state.key,{"I1":state},.51),"ask")

    def test_bad_timestamps_conflicting_codes_and_templates(self):
        for stamp in (-.1,0.,np.nan,np.inf):
            with self.assertRaises(ValueError):
                self.track.update(stamp,self.obs)
        for obs in (replace(self.obs,ids=(10,)),replace(self.obs,template_id="I1"),
                    replace(self.obs,fix=replace(self.obs.fix,rms_px=np.nan))):
            with self.assertRaises(ValueError):
                self.track.register(.1,obs,semantic_id="I1")
        for t in (.1,.2,.3):
            state = self.track.update(t,replace(self.obs,ids=(10,)))
        self.assertEqual(state.alarm,"association_mismatch")

    def test_guard_refuses_invalid_scene_and_clock_values(self):
        state = self.attach()
        self.assertTrue(gate(None,{"I1":state},.3))
        for change in (dict(confidence=np.nan),dict(velocity=np.ones(2)),dict(stamp=.31),
                       dict(pose_age=-.05),dict(pose_age=.301),dict(stamp=.1),
                       dict(T_base_object=np.zeros((4,4))),dict(grasp_offset_T=np.eye(3)),
                       dict(grasp_confidence=np.nan),dict(visibility="unrecognized")):
            with self.subTest(change=change):
                self.assertIsNotNone(gate(state.key,{"I1":replace(state,**change)},.3))
        self.assertIsNone(gate(state.key,{"I1":replace(state,pose_age=.1+.2)},.3))
        self.assertIsNotNone(gate(state.key,{"I1":state,"I2":None},.3))
