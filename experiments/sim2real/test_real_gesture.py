"""Real gesture-trigger parser and stable-frame latch tests."""
import unittest

import numpy as np

from real_gesture import RealGestureTrigger, gesture_cancel, gesture_request
from scene_watch import victory_landmarks


def scene(x=.372, y=-.136, stamp=1.):
    return dict(
        frame="z1_base", fixed_reference=True, geometry_source="mount_and_hole_pnp",
        reference_reason="optical_table_pnp", timestamp_monotonic=stamp,
        cube_view=dict(boxes=[[10, 20, 70, 80]], corner_status="six_vertices", points=6),
        objects=[dict(candidate="yellow_cube", geometry="grid_base_pnp", display_only=False,
                      held=False, is_grasped=None, center_m=[x, y, -.065])])


class FakeSource:
    def __init__(self, values):
        self.values = list(values)
        self.closed = False

    def __call__(self, rgb):
        return self.values.pop(0) if self.values else ("", 0.)

    def close(self):
        self.closed = True


class Point:
    def __init__(self, x, y, z=0.):
        self.x, self.y, self.z = x, y, z


def hand_points(ring_extended=False):
    pts = [Point(0., 0.) for _ in range(21)]
    pts[6] = Point(0.10, 0.20); pts[8] = Point(0.15, 0.40)
    pts[10] = Point(0.20, 0.20); pts[12] = Point(0.25, 0.40)
    pts[14] = Point(0.10, 0.10); pts[16] = Point(0.08, 0.08)
    pts[18] = Point(0.05, 0.05); pts[20] = Point(0.04, 0.04)
    if ring_extended:
        pts[14] = Point(0.10, 0.20); pts[16] = Point(0.12, 0.40)
    return pts


class RealGestureTests(unittest.TestCase):
    def test_landmark_victory_is_rotation_invariant(self):
        self.assertTrue(victory_landmarks(hand_points()))
        for turn in (1, -1):
            rotated = hand_points()
            for p in rotated:
                x, y = p.x, p.y
                p.x, p.y = (-y if turn == 1 else y), (x if turn == 1 else -x)
            self.assertTrue(victory_landmarks(rotated))
        mirrored = hand_points()
        for p in mirrored:
            p.x = -p.x
        self.assertTrue(victory_landmarks(mirrored))
        self.assertFalse(victory_landmarks(hand_points(ring_extended=True)))
    def test_conditional_pointing_request_and_cancel(self):
        for text in ("如果我出剪刀手就指向黄色方块", "看到我比耶就对准黄色小方块",
                     "看见我比V就把夹爪悬停在黄色方块上方", "剪刀手后跟随黄色方块"):
            with self.subTest(text=text):
                self.assertEqual(gesture_request(text),
                                 dict(gesture="Victory", action="point"))
        for text in ("不要出剪刀手指向黄色方块", "可以出剪刀手指向黄色方块吗？",
                     "黄色方块在哪", "把黄色方块拿起来", "看到我出剪刀手"):
            with self.subTest(text=text):
                self.assertIsNone(gesture_request(text))
        for text in ("取消", "停止等待", "别等了", "/hold", "/quit"):
            with self.subTest(text=text):
                self.assertTrue(gesture_cancel(text))
        self.assertFalse(gesture_cancel("跟着黄色方块"))

    def test_home_hold_and_other_gesture_actions(self):
        self.assertEqual(gesture_request("如果我握拳就回到原位"),
                         dict(gesture="Closed_Fist", action="home"))
        self.assertEqual(gesture_request("看到我握紧拳头就复位"),
                         dict(gesture="Closed_Fist", action="home"))
        self.assertEqual(gesture_request("如果张开手掌就停止"),
                         dict(gesture="Open_Palm", action="hold"))
        self.assertEqual(gesture_request("看到我竖起大拇指就保持"),
                         dict(gesture="Thumb_Up", action="hold"))
        self.assertEqual(gesture_request("握拳就指向黄色方块"),
                         dict(gesture="Closed_Fist", action="point"))
        for text in ("握拳", "握拳或剪刀手就回到原位", "握拳就把方块放回原位",
                     "看到我张开手掌", "如果握拳就回到原位吗？"):
            with self.subTest(text=text):
                self.assertIsNone(gesture_request(text))

    def test_trigger_accepts_configured_gesture_and_action(self):
        source = FakeSource([("Victory", .95), ("Victory", .95), ("Victory", .95),
                             ("Closed_Fist", .9), ("Closed_Fist", .9), ("Closed_Fist", .9)])
        watch = RealGestureTrigger(0., timeout=10., source=source,
                                   gesture="Closed_Fist", action="home")
        rgb = np.zeros((480, 640, 3), np.uint8)
        self.assertIn("回到原位", watch.description)
        for stamp in (1., 1.1, 1.3):
            watch.last_stamp = stamp  # skip the three Victory frames
            self.assertIsNone(watch.advance(scene(stamp=stamp+.01), rgb, stamp+.01))
        for stamp in (2., 2.1, 2.3):
            result = watch.advance(scene(stamp=stamp), rgb, stamp)
        self.assertEqual(result, "trigger")
        self.assertTrue(watch.triggered)

    def test_requires_three_hits_within_window(self):
        source = FakeSource([("Victory", .9), ("Victory", .95), ("Closed_Fist", .99),
                             ("Victory", .9), ("Victory", .40), ("Victory", .92)])
        watch = RealGestureTrigger(0., timeout=10., source=source)
        rgb = np.zeros((480, 640, 3), np.uint8)
        self.assertIsNone(watch.advance(scene(stamp=1.), rgb, 1.))
        self.assertIsNone(watch.advance(scene(stamp=1.), rgb, 1.05))  # same stamp
        self.assertIsNone(watch.advance(scene(stamp=1.1), rgb, 1.1))
        self.assertIsNone(watch.advance(scene(stamp=1.2), rgb, 1.2))  # fist does not reset history
        self.assertEqual(watch.frames, 2)
        # Third hit within 1 s and spanning >=0.25 s triggers.
        self.assertEqual(watch.advance(scene(stamp=1.3), rgb, 1.3), "trigger")
        self.assertTrue(watch.triggered)
        watch.close()
        self.assertTrue(source.closed)

    def test_gesture_does_not_depend_on_cube_pose_but_timeout_is_reported(self):
        source = FakeSource([("Victory", .9)] * 20)
        watch = RealGestureTrigger(0., timeout=2., source=source)
        rgb = np.zeros((480, 640, 3), np.uint8)
        bad = scene(stamp=1.)
        bad["cube_view"]["corner_status"] = "waiting"
        for stamp in (1., 1.1, 1.3):
            bad["timestamp_monotonic"] = stamp
            result = watch.advance(bad, rgb, stamp)
            if stamp < 1.3:
                self.assertIsNone(result)
            else:
                self.assertEqual(result, "trigger")
        watch2 = RealGestureTrigger(0., timeout=2., source=source)
        self.assertEqual(watch2.advance(scene(stamp=3.1), rgb, 3.1), "timeout")
