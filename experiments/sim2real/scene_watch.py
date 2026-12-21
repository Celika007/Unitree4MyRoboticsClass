"""One-shot gesture and disappearance events for the measured blue board, simulation only."""
from dataclasses import dataclass
from pathlib import Path

import numpy as np

if __package__:
    from .scene_planner import LABELS, confirmed
else:
    from scene_planner import LABELS, confirmed


WINDOW = 120.
DWELL = 1.
MIN_FRAMES = 6


def gesture_landmarks(landmarks):
    """Rotation/mirror-invariant gesture fallback from 21 MediaPipe hand points."""
    try:
        pts = np.array([[p.x, p.y, p.z] for p in landmarks], dtype=float)
    except (AttributeError, TypeError, ValueError):
        return None
    if pts.shape != (21, 3) or not np.isfinite(pts).all():
        return None
    wrist = pts[0]
    def reach(tip, pip):
        return float(np.linalg.norm(pts[tip]-wrist) /
                     max(1e-6, np.linalg.norm(pts[pip]-wrist)))
    index, middle = reach(8, 6), reach(12, 10)
    ring, pinky = reach(16, 14), reach(20, 18)
    thumb = reach(4, 2)
    four = (index, middle, ring, pinky)
    if index >= 1.12 and middle >= 1.12 and ring <= .85 and pinky <= .85:
        return "Victory"
    if index >= 1.12 and middle <= .85 and ring <= .85 and pinky <= .85:
        return "Pointing_Up"
    if min(four) >= 1.05:
        return "Open_Palm"
    if max(four) <= .85 and thumb <= 1.25:
        return "Closed_Fist"
    return None


def victory_landmarks(landmarks):
    return gesture_landmarks(landmarks) == "Victory"


class GestureSource:
    """Lazy CPU recognizer. No image leaves this process."""
    def __init__(self):
        import mediapipe as mp
        self.mp = mp
        model = Path.home()/".cache/z1-models/gestures/gesture_recognizer.task"
        options = mp.tasks.vision.GestureRecognizerOptions(
            base_options=mp.tasks.BaseOptions(model_asset_path=str(model)),
            running_mode=mp.tasks.vision.RunningMode.IMAGE,
            num_hands=1,
            min_hand_detection_confidence=.35,
            min_hand_presence_confidence=.35,
            min_tracking_confidence=.35)
        self.recognizer = mp.tasks.vision.GestureRecognizer.create_from_options(options)
        self.last_hand = False
        self.last_source = ""

    def __call__(self, rgb):
        image = self.mp.Image(image_format=self.mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb))
        result = self.recognizer.recognize(image)
        self.last_hand = bool(result.hand_landmarks)
        self.last_source = ""
        if not self.last_hand:
            return "", 0.
        label, score = "", 0.
        if result.gestures:
            best = result.gestures[0][0]
            label, score = best.category_name, best.score
        geometric = gesture_landmarks(result.hand_landmarks[0])
        if geometric in ("Victory", "Closed_Fist", "Open_Palm", "Pointing_Up"):
            if label == geometric and .55 <= score <= 1.:
                self.last_source = "model"
                return label, score
            self.last_source = "landmarks"
            return geometric, .8
        if label and .55 <= score <= 1.:
            self.last_source = "model"
            return label, score
        self.last_source = "model" if label else ""
        return label, score

    def close(self):
        self.recognizer.close()


def clear_fraction(rgb, bbox):
    """Measure exposed blue board in the lower centre of the last observed footprint."""
    x, y, w, h = bbox
    area = rgb[y+h//2:y+9*h//10, x+w//4:x+3*w//4]
    if not area.size:
        return 0.
    r, g, b = area.astype(np.int16).transpose(2, 0, 1)
    return float(np.mean((b > r+15) & (b > g+6)))


@dataclass
class SceneWatch:
    spec: dict
    started: float
    last_stamp: float = -1.
    absent_since: float = 0.
    frames: int = 0
    checking: bool = False
    clear: float = 0.
    gesture_source: object = None
    gesture_label: str = ""
    confidence: float = 0.

    @property
    def description(self):
        if self.spec["event"][0] == "gesture":
            return f"等待 {self.spec['event'][1]}，目标 {self.spec['target_id']}"
        return f"等待{LABELS[self.spec['watched']]}离开蓝板，目标 {self.spec['target_id']}"

    def advance(self, scene, rgb, now):
        """Require distinct raw frames, stable IDs, a visible board and an exposed footprint."""
        if not 0 <= now - self.started <= WINDOW:
            raise ValueError("条件监测已超时")
        if not scene or rgb is None or scene.get("frame") != "z1_base":
            raise ValueError("监测期间相机中断")
        stamp = scene["timestamp_monotonic"]
        if not -.02 <= now - stamp <= .5 or stamp < self.last_stamp:
            raise ValueError("监测帧失效")
        if stamp == self.last_stamp:
            return False
        if self.last_stamp >= 0 and stamp - self.last_stamp > .5:
            raise ValueError("监测期间图像不连续")
        self.last_stamp = stamp
        if scene.get("status") == "board_missing":
            raise ValueError("看不到蓝板，不能推断物体已经离开")
        targets = [o for o in scene["objects"] if o["candidate"] == self.spec["target"]]
        if any(o["id"] != self.spec["target_id"] for o in targets):
            raise ValueError("条件任务的目标 ID 已改变")
        if self.spec["event"][0] == "gesture":
            if self.checking:
                if len(targets) != 1:
                    raise ValueError("手势触发后目标丢失")
                return False
            if self.gesture_source is None:
                raise ValueError("手势识别器未加载")
            self.gesture_label, self.confidence = self.gesture_source(rgb)
            if (self.gesture_label != self.spec["event"][1] or not .65 <= self.confidence <= 1.
                    or len(targets) != 1 or scene.get("status") != "observed"
                    or scene.get("detection_status") in ("acquiring","ambiguous","board_missing")):
                self.frames = 0
                return False
            if self.frames == 0:
                self.absent_since = stamp
            self.frames += 1
            return self.frames >= 3 and stamp-self.absent_since >= .25
        source = [o for o in scene["objects"] if o["candidate"] == self.spec["watched"]]
        if source and any(o["id"] != self.spec["source_id"] for o in source):
            raise ValueError("被观察物 ID 已改变")
        if source:
            self.spec["bbox"] = source[0]["bbox_xywh_px"]
        self.clear = clear_fraction(rgb, self.spec["bbox"])
        valid = (scene.get("status") == "observed" and len(targets) == 1 and not source
                 and scene.get("detection_status") not in ("acquiring", "ambiguous", "board_missing")
                 and self.spec["watched"] not in scene.get("raw_kinds", [])
                 and self.clear >= .65)
        if not valid:
            self.frames = 0
            if self.checking:
                raise ValueError("条件在复核或预览期间改变")
            return False
        if not self.frames:
            self.absent_since = stamp
        self.frames += 1
        return not self.checking and self.frames >= MIN_FRAMES and stamp - self.absent_since >= DWELL

    def verify(self, question, plan, semantics, program=None):
        """Reject any substitution on the fresh re-plan, including a different physical instance."""
        if (not self.checking or question != self.spec["action"] or not semantics or
                not any(o["id"] == self.spec["target_id"] and o["candidate"] == self.spec["target"]
                        for o in confirmed(semantics)) or
                any(o["candidate"] == self.spec.get("watched") for o in semantics["objects"])):
            raise ValueError("新图像与登记的条件或目标不一致")
        if self.spec["expected"] is not None:
            if plan != self.spec["expected"] or program:
                raise ValueError("新计划与登记的对准目标不一致")
        elif plan or not program or program["steps"] != self.spec["steps"]:
            raise ValueError("触发后动作序列改变")
