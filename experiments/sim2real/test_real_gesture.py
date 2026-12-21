"""Real gesture-trigger parser and stable-frame latch tests."""
import unittest

import numpy as np

from real_gesture import RealGestureTrigger, gesture_cancel, gesture_request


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


class RealGestureTests(unittest.TestCase):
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

    def test_requires_three_distinct_frames_and_valid_cube(self):
        source = FakeSource([("Victory", .9), ("Victory", .95), ("Closed_Fist", .99),
                             ("Victory", .9), ("Victory", .91), ("Victory", .92),
                             ("Victory", .93)])
        watch = RealGestureTrigger(0., timeout=10., source=source)
        rgb = np.zeros((480, 640, 3), np.uint8)
        self.assertIsNone(watch.advance(scene(stamp=1.), rgb, 1.))
        self.assertIsNone(watch.advance(scene(stamp=1.), rgb, 1.05))  # same stamp
        self.assertIsNone(watch.advance(scene(stamp=1.1), rgb, 1.1))
        self.assertIsNone(watch.advance(scene(stamp=1.2), rgb, 1.2))  # fist resets
        self.assertEqual(watch.frames, 0)
        self.assertIsNone(watch.advance(scene(stamp=1.3), rgb, 1.3))
        self.assertIsNone(watch.advance(scene(stamp=1.4), rgb, 1.4))
        # Three frames but only 0.1 s span: still waiting.
        self.assertIsNone(watch.advance(scene(stamp=1.45), rgb, 1.45))
        self.assertEqual(watch.frames, 3)
        self.assertEqual(watch.advance(scene(stamp=1.55), rgb, 1.55), "trigger")
        self.assertTrue(watch.triggered)
        watch.close()
        self.assertTrue(source.closed)

    def test_missing_cube_resets_and_timeout_is_reported(self):
        source = FakeSource([("Victory", .9)] * 20)
        watch = RealGestureTrigger(0., timeout=2., source=source)
        rgb = np.zeros((480, 640, 3), np.uint8)
        bad = scene(stamp=1.)
        bad["cube_view"]["corner_status"] = "waiting"
        self.assertIsNone(watch.advance(bad, rgb, 1.))
        self.assertEqual(watch.frames, 0)
        self.assertEqual(watch.advance(scene(stamp=3.1), rgb, 3.1), "timeout")
