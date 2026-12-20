"""Associate geometric proposals with sparse semantic confirmations."""
from dataclasses import dataclass

import numpy as np

from .language import Decision, Identity
from .markers import RgbFrontend
from .tracking import Tracker, Visibility


def catalog(objects):
    """Only labels, size priors and tag families may cross the simulation boundary."""
    items = {o["id"]:{k:o[k] for k in ("candidate","size_m","code")} for o in objects}
    if len(items)!=len(objects) or len({o["code"] for o in objects})!=len(items):
        raise ValueError("实例编号或面板编号重复")
    return items


@dataclass(frozen=True)
class Request:
    decision: Decision
    keys: tuple
    text: str

    @property
    def key(self):
        return next(k for k in self.keys if k[0]==self.decision.instance_id)


class Registry:
    def __init__(self, camera, inventory, *, support_z, model=None):
        self.inventory = inventory
        self.frontend = RgbFrontend(camera)
        self.model = model
        self.support_z = support_z
        self.tracks = {k:Tracker(camera,k,v["code"],v["size_m"]) for k,v in inventory.items()}
        self.labels = {}
        self.failures = {}
        self.pending = None

    @property
    def states(self):
        return {k:t.state for k,t in self.tracks.items() if t.state is not None}

    @property
    def identities(self):
        return [Identity(k,self.labels[k],float(np.mean(s.roi[[0,2]])),s.generation)
                for k,s in self.states.items() if s.visibility != Visibility.LOST
                and s.roi is not None and k in self.labels]

    @property
    def keys(self):
        return tuple(sorted(o.key for o in self.identities))

    def register(self, rgb, stamp, *, resting):
        """Exactly one full scan per explicit request. A lost identity gets a new generation."""
        need = [k for k,t in self.tracks.items() if t.state is None or t.state.visibility==Visibility.LOST]
        if not need:
            return
        self.pending = None
        hits = self.frontend.detect(rgb,registration=True)
        for k in need:
            t = self.tracks[k]
            obs = self.frontend.observe(rgb,t.code,t.size,registration=True,resting=resting,
                support_z=self.support_z if resting else None,detections=hits)
            if obs.fix is None or obs.roi is None:
                self.failures[k] = "no_geometric_fix"
                continue
            expected = self.inventory[k]["candidate"]
            # In --demo the class is explicitly supplied by the fixture catalog.
            label = expected if self.model is None else self.model.identify(rgb,obs.roi)
            if label!=expected:
                self.failures[k] = "unconfirmed_identity"
                continue
            t.register(stamp,obs,semantic_id=k,rgb=rgb)
            self.labels[k] = label
            self.failures.pop(k,None)

    def request(self, text, rgb, *, answer=None):
        if self.model is None:
            raise ValueError("自然语言请求需要本地 Qwen")
        identities = self.identities
        if answer is not None:
            if self.pending is None or self.pending.keys != self.keys or self.pending.text != text:
                raise ValueError("实例或请求已变化，请重新发出指令")
            # Keep the model's own question out of the user's action request.
            chosen = [o for o in identities if o.instance_id==answer.strip()]
            if chosen:
                identities = chosen
                text = f"{text}。用户补充为{chosen[0].instance_id}"
            else:
                text = f"{text}。用户补充为{answer}"
        self.pending = None
        if not identities:
            decision = Decision("none")
        elif self.failures or len(self.keys) != len(self.inventory):
            decision = self.model.ask(text,self.identities,"有实例未识别，需重新确认当前场景")
        else:
            decision = self.model.decide(text,rgb,identities)
        request = Request(decision,self.keys,text)
        if decision.task=="ask":
            self.pending = request
        return request
