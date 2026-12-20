"""One-shot event test using separate static gesture samples, never a live handoff."""
from pathlib import Path

import cv2

if "." in __package__:
    from ..scene_watch import GestureSource, SceneWatch
else:
    from scene_watch import GestureSource, SceneWatch


class Victory:
    def __init__(self, request, registry, source):
        if request.decision.trigger!="victory" or request.keys!=registry.keys:
            raise ValueError("需要有效的条件目标")
        self.request = request
        self.registry = registry
        self.used = self.ready = False
        label = registry.labels[request.key[0]]
        spec = dict(event=["gesture","Victory"], target=label,target_id=request.key[0])
        self.watch = SceneWatch(spec,0.,gesture_source=source)
        self.rows = []

    def observe(self, rgb, stamp, sample):
        if self.used or self.ready or self.request.keys!=self.registry.keys:
            raise ValueError("条件已使用或实例已改变")
        scene = dict(status="observed",frame="z1_base",timestamp_monotonic=stamp,
                     objects=[dict(id=o.instance_id,candidate=o.label) for o in self.registry.identities])
        self.ready = self.watch.advance(scene,rgb,stamp)
        self.rows.append(dict(stamp=stamp,sample=sample,recognized=self.watch.gesture_label,
                              score=self.watch.confidence,trigger=self.ready))
        return self.ready

    def consume(self, request):
        if (not self.ready or self.used or request!=self.request
                or request.keys!=self.registry.keys):
            return False
        self.used = True
        return True


def gesture_fixture(request, registry, board_rgb):
    source = GestureSource()
    try:
        event = Victory(request,registry,source)
        for sample in ("no_hand","fist","thumb_up","victory"):
            if sample=="no_hand":
                frame = board_rgb
            else:
                path = Path.home()/f".cache/z1-models/gestures/{sample}.jpg"
                if not path.is_file():
                    raise ValueError(f"缺少离线样本 {path.name}")
                frame = cv2.cvtColor(cv2.imread(str(path)),cv2.COLOR_BGR2RGB)
            for _ in range(4):
                if event.observe(frame,(len(event.rows)+1)*.1,sample):
                    if sample!="victory":
                        raise ValueError("非目标手势误触发")
                    return event
        return event
    finally:
        source.close()
