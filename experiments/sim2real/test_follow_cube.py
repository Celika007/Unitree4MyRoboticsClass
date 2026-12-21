"""Closed-loop yellow-cube follower unit checks without opening devices."""
import unittest

import numpy as np

from follow_cube import FollowCube, cube_observation, follow_intent
from link import JOINTCTRL
from twin.grasp_path import bounds
from twin.payload import tcp_from_encoders


def scene(x=.372, y=-.136, stamp=1., **changes):
    state = dict(
        frame="z1_base", fixed_reference=True, geometry_source="mount_and_hole_pnp",
        reference_reason="optical_table_pnp", timestamp_monotonic=stamp,
        cube_view=dict(boxes=[[10, 20, 70, 80]], corner_status="six_vertices", points=6),
        objects=[dict(candidate="yellow_cube", geometry="grid_base_pnp", display_only=False,
                      held=False, is_grasped=None, center_m=[x, y, -.065])])
    state.update(changes)
    return state


class FakeLink:
    def __init__(self, q):
        arm = bounds()
        self.limits = np.column_stack([arm, [-2.5, 2.5]]).T
        self.measured = np.asarray(q, float).copy()
        self.reference = self.measured.copy()
        self.goal = None
        self.mode = JOINTCTRL
        self.calls = []
        self.held = False

    def snapshot(self):
        return self.measured.copy(), "test"

    def apply(self, target, *, synchronized=False):
        target = np.asarray(target, float)
        assert target.shape == (7,) and np.isfinite(target).all()
        self.goal = target.copy()
        self.reference = self.measured.copy()
        self.calls.append(("apply", target.copy()))

    def retarget(self, target, *, hover_dt=None, approach_dt=None, rate=None, accel=None):
        target = np.asarray(target, float)
        assert target.shape == (7,) and np.isfinite(target).all()
        assert abs(target[6]-self.goal[6]) <= 1e-6
        assert .004 <= hover_dt <= .05
        self.goal = target.copy()
        self.calls.append(("retarget", target.copy(), rate, accel, hover_dt))

    def hold(self):
        self.held = True
        if self.measured is not None:
            self.goal = self.measured.copy()
            self.reference = self.measured.copy()


class FollowCubeTests(unittest.TestCase):
    def test_observation_requires_six_vertex_fixed_base_pose(self):
        xy, reason = cube_observation(scene())
        np.testing.assert_allclose(xy, [.372, -.136])
        self.assertIsNone(reason)
        for change, word in (
                (dict(fixed_reference=False), "reference"), (dict(frame=None), "no_frame"),
                (dict(geometry_source="untagged_resting_estimate"), "reference_not_fixed"),
                (dict(reference_reason="partial_mount_pnp"), "reference_not_fixed"),
                (dict(cube_view=dict(boxes=[], corner_status="six_vertices", points=6)), "ambiguous"),
                (dict(cube_view=dict(boxes=[[0, 0, 1, 1]], corner_status="support_edges", points=6)),
                 "six_vertices"),
                (dict(cube_view=dict(boxes=[[0, 0, 1, 1]], corner_status="six_vertices", points=5)),
                 "six_vertices"),
                (dict(objects=[dict(scene()["objects"][0], geometry="silhouette_free_depth")]), "pnp"),
                (dict(objects=[dict(scene()["objects"][0], display_only=True)]), "pnp"),
                (dict(objects=[dict(scene()["objects"][0], held=True)]), "pnp"),
                (dict(objects=[scene()["objects"][0], scene()["objects"][0]]), "ambiguous"),
                (dict(objects=[dict(scene()["objects"][0], center_m=[float("nan"), 0, 0])]), "invalid")):
            with self.subTest(change=change):
                xy, reason = cube_observation(scene(**change))
                self.assertIsNone(xy)
                self.assertIn(word, reason)
        # RealParcelTracker omits visibility/held keys on its published objects.
        lean = scene()
        for key in ("held", "is_grasped"):
            lean["objects"][0].pop(key)
        xy, reason = cube_observation(lean)
        self.assertIsNotNone(xy)
        self.assertIsNone(reason)

    def test_follow_holds_opening_and_stops_on_loss(self):
        q0 = np.array([0., 1.45, -1.1, -.35, 0., 0., -.4])
        link = FakeLink(q0)
        follower = FollowCube(link, rate_deg=20.)
        message = follower.start(q0, scene(stamp=1.), now=10.)
        self.assertTrue(follower.active)
        self.assertIn("JOINTCTRL", message)
        self.assertEqual(link.calls[0][0], "apply")
        np.testing.assert_allclose(link.calls[0][1], q0)
        follower.update(scene(x=.372, y=-.136, stamp=1.1), 10.02)
        self.assertEqual(follower.state, "following")
        retargets = [call for call in link.calls if call[0] == "retarget"]
        self.assertTrue(retargets)
        self.assertAlmostEqual(retargets[-1][1][6], q0[6])
        self.assertAlmostEqual(retargets[-1][2], np.deg2rad(20.))
        self.assertAlmostEqual(retargets[-1][3], np.deg2rad(60.))
        target_tcp = tcp_from_encoders(retargets[-1][1])
        np.testing.assert_allclose(target_tcp[:3, 3], [.372, -.136, .120], atol=2e-3)
        # Move the cube; the next control steps produce a different joint target.
        link.measured = link.reference.copy()
        previous = retargets[-1][1].copy()
        for step in range(3):
            link.measured = link.reference.copy()
            follower.update(scene(x=.39, y=-.11, stamp=1.2+step*.1), 10.05+step*.02)
        retargets = [call for call in link.calls if call[0] == "retarget"]
        self.assertGreater(np.linalg.norm(retargets[-1][1]-previous), 1e-3)
        self.assertAlmostEqual(retargets[-1][1][6], q0[6])
        # A lost observation holds the current position and waits; it does not
        # end the session. A fresh frame resumes following automatically.
        follower.update(None, 10.3)
        self.assertTrue(follower.active)
        self.assertEqual(follower.state, "waiting")
        self.assertTrue(link.held)
        self.assertIn("保持原位", follower.message)
        follower.update(None, 11.0)
        self.assertTrue(follower.active)
        self.assertEqual(follower.state, "waiting")
        before = len([c for c in link.calls if c[0] == "retarget"])
        follower.update(scene(x=.372, y=-.136, stamp=2.0), 11.2)
        self.assertTrue(follower.active)
        self.assertIn(follower.state, ("following", "resuming"))
        self.assertGreater(len([c for c in link.calls if c[0] == "retarget"]), before)
        # Only an explicit stop ends the follower.
        follower.stop("停止跟随")
        self.assertFalse(follower.active)
        self.assertEqual(follower.state, "holding")
        self.assertIn("停止跟随", follower.message)

    def test_natural_language_follow_intent(self):
        for text in ("开始跟随黄色方块", "跟着黄色方块", "帮我实时跟踪黄色小方块",
                     "跟随移动的黄色方块", "跟着黄块走", "follow the yellow cube",
                     "track yellow block", "/follow"):
            with self.subTest(text=text):
                self.assertEqual(follow_intent(text), "start")
        for text in ("停止跟随", "别跟了", "取消跟随", "不用跟着黄色方块了", "stop following"):
            with self.subTest(text=text):
                self.assertEqual(follow_intent(text), "stop")
        for text in ("黄色方块在哪", "可以跟随黄色方块吗？", "把黄色方块拿起来",
                     "跟随快递盒", "不要动黄色方块", "停止"):
            with self.subTest(text=text):
                self.assertIsNone(follow_intent(text))

    def test_start_rejects_missing_cube_and_rate_is_bounded(self):
        q0 = np.zeros(7)
        q0[1] = 1.45
        link = FakeLink(q0)
        with self.assertRaises(ValueError):
            FollowCube(link, rate_deg=1.)
        with self.assertRaises(ValueError):
            FollowCube(link, rate_deg=41.)
        follower = FollowCube(link, rate_deg=20.)
        with self.assertRaises(ValueError):
            follower.start(q0, scene(fixed_reference=False), 10.)
        self.assertEqual(link.calls, [])
        self.assertFalse(follower.active)
        follower.start(q0, scene(stamp=1.), 10.)
        follower.update(scene(x=.85, y=0., stamp=1.1), 10.02)
        self.assertTrue(follower.active)
        self.assertEqual(follower.state, "waiting")
        self.assertTrue(link.held)
        self.assertIn("工作区", follower.message)
        follower.update(scene(x=.372, y=-.136, stamp=2.0), 10.2)
        self.assertTrue(follower.active)
        self.assertNotEqual(follower.state, "waiting")
        follower.stop("停止跟随")
