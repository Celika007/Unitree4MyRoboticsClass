"""Real-camera one-shot gesture trigger for pointing at the yellow cube.

A conditional sentence arms a passive watcher. Only a stable Victory gesture
with a valid six-vertex yellow-cube target starts the follower; no instruction
alone moves the arm until the gesture is observed.
"""
from collections import deque
import re

import numpy as np

if __package__:
    from .scene_watch import GestureSource
else:
    from scene_watch import GestureSource

GESTURE_TEXT = re.compile(
    r"剪刀手|比耶|比\s*[Vv]|[Vv]\s*(?:字|手势)|胜利手势|victory|peace\s*sign", re.I)
ACTION_TEXT = re.compile(r"指向|对准|对齐|悬停|上方|正上|跟着|跟随|跟踪|跟住|追着")
YELLOW_TEXT = re.compile(r"黄色|黄块|黄小|小黄|yellow", re.I)
NEGATIVE_TEXT = re.compile(
    r"不要|别|不用|禁止|怎么|如何|为什么|能否|是否|[?？]|吗\s*[。！!]?$", re.I)
CANCEL_TEXT = re.compile(r"停止|停下|取消|别|不用|不要|关闭|结束")
MIN_FRAMES = 3
MIN_SPAN = .25
MIN_SCORE = .55
HIT_WINDOW = 1.0


def gesture_request(text):
    """Return a gesture trigger spec for a conditional pointing sentence."""
    if not isinstance(text, str):
        return None
    value = text.strip()
    if not value:
        return None
    if not GESTURE_TEXT.search(value):
        return None
    if not ACTION_TEXT.search(value) or not YELLOW_TEXT.search(value):
        return None
    if NEGATIVE_TEXT.search(value):
        return None
    return dict(gesture="Victory", action="point")


def gesture_cancel(text):
    if not isinstance(text, str):
        return False
    value = text.strip()
    if value in ("/hold", "/quit"):
        return True
    return bool(CANCEL_TEXT.search(value))


class RealGestureTrigger:
    """Accumulate stable Victory recognitions over distinct real camera frames."""

    def __init__(self, started, *, timeout=120., source=None):
        self.started = float(started)
        self.timeout = float(timeout)
        self.source = GestureSource() if source is None else source
        self.last_stamp = -1.
        self.since = 0.
        self.frames = 0
        self.history = deque()
        self.label = ""
        self.confidence = 0.
        self.source_kind = ""
        self.triggered = False

    @property
    def hand_detected(self):
        return bool(getattr(self.source, "last_hand", False))

    @property
    def description(self):
        if self.label:
            suffix = " (landmark)" if self.source_kind == "landmarks" else ""
            state = f"{self.label} {self.confidence:.2f}{suffix}"
        else:
            state = "检测到手，未识别手势" if self.hand_detected else "未检测到手"
        return f"等待剪刀手 · {state} · 命中 {self.frames} 帧"

    def advance(self, scene, rgb, now):
        if now-self.started > self.timeout:
            return "timeout"
        if not scene or rgb is None or scene.get("frame") != "z1_base":
            self.frames = 0
            return None
        stamp = scene.get("timestamp_monotonic")
        if not isinstance(stamp, (int, float)) or not np.isfinite(stamp):
            self.frames = 0
            return None
        if stamp <= self.last_stamp:
            return None
        self.last_stamp = float(stamp)
        label, score = self.source(rgb)
        try:
            score = float(score)
        except (TypeError, ValueError):
            score = 0.
        self.label, self.confidence = str(label), score
        self.source_kind = str(getattr(self.source, "last_source", ""))
        hit = self.label == "Victory" and MIN_SCORE <= self.confidence <= 1.
        self.history.append((float(stamp), hit))
        while self.history and self.history[0][0] < stamp-HIT_WINDOW:
            self.history.popleft()
        hits = [entry for entry in self.history if entry[1]]
        self.frames = len(hits)
        if len(hits) >= MIN_FRAMES and hits[-1][0]-hits[0][0] >= MIN_SPAN-1e-9:
            self.since = hits[0][0]
            self.triggered = True
            return "trigger"
        return None

    def close(self):
        close = getattr(self.source, "close", None)
        if close is not None:
            try:
                close()
            except (OSError, RuntimeError):
                pass
