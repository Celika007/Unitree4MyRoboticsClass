"""Real-camera one-shot gesture triggers for pointing, holding or returning home.

A conditional sentence arms a passive watcher. Only a stable target gesture
over real camera frames starts the requested action; no instruction alone moves
the arm until the gesture is observed.
"""
from collections import deque
import re

import numpy as np

if __package__:
    from .scene_watch import GestureSource
else:
    from scene_watch import GestureSource

GESTURES = (
    ("Victory", re.compile(r"剪刀手|比耶|比\s*[Vv]|[Vv]\s*(?:字|手势)|胜利手势|victory|peace\s*sign", re.I)),
    ("Closed_Fist", re.compile(r"握拳|拳头|攥拳|握紧拳|握一下拳|closed\s*fist|\bfist\b", re.I)),
    ("Open_Palm", re.compile(r"张开手掌|展开手掌|摊开手掌|亮出手掌|五指张开|张开手|open\s*palm", re.I)),
    ("Pointing_Up", re.compile(r"竖起食指|食指朝上|食指向上|pointing\s*up", re.I)),
    ("Thumb_Up", re.compile(r"竖起大拇指|竖大拇指|大拇指向上|点赞|thumb\s*up", re.I)),
    ("Thumb_Down", re.compile(r"大拇指向下|拇指向下|thumb\s*down", re.I)),
    ("ILoveYou", re.compile(r"我爱你手势|i\s*love\s*you", re.I)),
)
GESTURE_CN = {"Victory": "剪刀手", "Closed_Fist": "握拳", "Open_Palm": "张开手掌",
              "Pointing_Up": "竖起食指", "Thumb_Up": "竖大拇指", "Thumb_Down": "大拇指向下",
              "ILoveYou": "我爱你手势"}
ACTION_CN = {"point": "指向黄色方块", "home": "回到原位", "hold": "保持当前位置"}
HOME_TEXT = re.compile(
    r"(?<!放)回到?原位|复位|回零|归零|回到?初始(?:位|位置|姿态)?|回初始|"
    r"回到?起点|回到?上电|返回原位|return\s+home|go\s+home", re.I)
HOLD_TEXT = re.compile(r"停止|停下|停住|保持|暂停|\bhold\b|\bstop\b", re.I)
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
    """Return {'gesture','action'} for a conditional gesture sentence."""
    if not isinstance(text, str):
        return None
    value = text.strip()
    if not value or NEGATIVE_TEXT.search(value):
        return None
    found = [name for name, pattern in GESTURES if pattern.search(value)]
    if len(found) != 1:
        return None
    gesture = found[0]
    if HOME_TEXT.search(value):
        return dict(gesture=gesture, action="home")
    if HOLD_TEXT.search(value):
        return dict(gesture=gesture, action="hold")
    if ACTION_TEXT.search(value) and YELLOW_TEXT.search(value):
        return dict(gesture=gesture, action="point")
    return None


def gesture_cancel(text):
    if not isinstance(text, str):
        return False
    value = text.strip()
    if value in ("/hold", "/quit"):
        return True
    return bool(CANCEL_TEXT.search(value))


class RealGestureTrigger:
    """Accumulate stable target-gesture recognitions over distinct real frames."""

    def __init__(self, started, *, timeout=120., source=None,
                 gesture="Victory", action="point"):
        if gesture not in GESTURE_CN:
            raise ValueError("未知手势")
        if action not in ACTION_CN:
            raise ValueError("未知手势动作")
        self.started = float(started)
        self.timeout = float(timeout)
        self.gesture = gesture
        self.action = action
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
        return f"等待{GESTURE_CN[self.gesture]} · {state} · 命中 {self.frames} 帧 → {ACTION_CN[self.action]}"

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
        hit = self.label == self.gesture and MIN_SCORE <= self.confidence <= 1.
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
