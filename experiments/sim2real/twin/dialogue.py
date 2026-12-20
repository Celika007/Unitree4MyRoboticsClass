"""Local-only VLM binding for an observation stream. No motion interface is imported."""
from dataclasses import asdict
from datetime import datetime
import json
from pathlib import Path
import queue
import select
import sys
from time import monotonic

import numpy as np

if "." in __package__:
    from ..model_lifecycle import ModelWorker, cuda_oom, follow_parent
else:
    from model_lifecycle import ModelWorker, cuda_oom, follow_parent

from .language import Decision, Identity, listing, local_model, parse


def visible(scene):
    if not scene["fixed_reference"]:
        return []
    return sorted((o for o in scene["objects"] if o["measured"] and
                   o["visibility"]=="high" and not o["held"]),key=lambda o:o["bbox_xyxy"][0])


def keys(scene):
    return tuple((o["id"],o["generation"]) for o in visible(scene))


def confirmed(model,rgb,scene):
    result = []
    for o in visible(scene):
        roi = o["bbox_xyxy"]
        label = model.identify(rgb,roi)
        if label==o["candidate"]:
            result.append(Identity(o["id"],label,(roi[0]+roi[2])/2,o["generation"]))
    return result


def unchanged(old, current):
    return keys(old)==keys(current) and all(
        np.linalg.norm(np.subtract(a["center_m"],b["center_m"]))<.02
        and abs((a.get("yaw_deg",0.)-b.get("yaw_deg",0.)+180.)%360.-180.)<15.
        for a,b in zip(visible(old),visible(current)))


def interpret(model,text,rgb,identities,*,reply=None):
    """A reply can narrow the inventory, never approve a different command on its own."""
    if not identities:
        return Decision("none")
    if reply:
        chosen = [o for o in identities if o.instance_id==reply.strip()]
        identities = chosen or identities
        text += "。用户补充为"+reply
    d = model.decide(text,rgb,identities)
    return parse(json.dumps(asdict(d)),[o.instance_id for o in identities])


def handle(model,job):
    rgb,scene = job["rgb"],job["scene"]
    if job["kind"]=="bind":
        return confirmed(model,rgb,scene)
    if job["kind"]=="describe":
        return model.generate("description","只回答当前图片里的观察问题。不要声称已经执行动作。"
                "看不清就说明，不猜对象深度、坐标或触觉。",job["text"],rgb,tokens=112)
    ids = job["identities"]
    if not ids:
        return Decision("none")
    if len(ids)<len(scene["states"]):
        return model.ask(job["text"],ids,"部分目标不可见，需要确认实例或重新观察")
    return interpret(model,job["text"],rgb,ids,reply=job.get("reply"))


def worker(requests,replies,size):
    try:
        follow_parent()
        with local_model(size) as model:
            replies.put(("ready",None))
            while True:
                job = requests.get()
                if job is None:
                    break
                result = handle(model,job)
                model.calls.clear()
                replies.put(("result",result))
    except Exception as exc:
        msg = "显存不足，关闭其他模型或用 --model 2b" if cuda_oom(exc) else str(exc)
        replies.put(("error",msg))


class Dialogue:
    """One pending inference, no image backlog. Input and responses are polled per frame."""
    def __init__(self,size,*,record=True):
        self.model = ModelWorker(worker,size)
        self.size = size
        self.record = record
        self.log = None
        self.ready = False
        self.failed = False
        self.inflight = None
        self.bound = None
        self.identities = []
        self.question = None
        self.retry_at = 0.
        self.pending = None
        self.closed = False
        self.resolved = None
        self.cancelled = False

    def __enter__(self):
        if self.record:
            root = Path(__file__).resolve().parents[1]/"logs"/"explicit"/"dialogues"
            root.mkdir(parents=True,exist_ok=True)
            self.log = root/(datetime.now().strftime("%Y%m%d-%H%M%S-%f")+".jsonl")
            print("本地意图记录",self.log,flush=True)
        self.model.start()
        print("只读对话正在加载。输入任务查看语义结果，/看图 问题、/状态、/取消 或 exit。",flush=True)
        return self

    def __exit__(self,*args):
        try:
            if self.ready and self.model.process.is_alive():
                try:
                    self.model.requests.put_nowait(None)
                except queue.Full:
                    pass
                self.model.process.join(timeout=4.)
        finally:
            self.model.close()

    def trace(self,kind,scene,**data):
        if self.log is not None:
            entry = dict(t=scene["timestamp"],model=self.size,kind=kind,keys=keys(scene),
                         control_valid=False,hardware_commands=0,**data)
            with self.log.open("a",encoding="utf-8") as f:
                f.write(json.dumps(entry,ensure_ascii=False)+"\n")

    def submit(self,kind,rgb,scene,**values):
        job = dict(kind=kind,rgb=rgb,scene=scene,**values)
        self.model.requests.put_nowait(job)
        self.inflight = job

    def receive(self,scene,now):
        try:
            tag,value = self.model.responses.get_nowait()
        except queue.Empty:
            if not self.failed and not self.model.process.is_alive():
                self.failed = True
                print("模型已退出，继续只读观察。",flush=True)
            return
        if tag=="error":
            self.failed = True
            print("模型不可用，继续只读观察。",value,flush=True)
            return
        if tag=="ready":
            self.ready = True
            print("Qwen 已加载。这里仅解释指令，不会驱动实机。",flush=True)
            return
        job,self.inflight = self.inflight,None
        if job is None or job.get("cancelled"):
            return
        if job["kind"]=="describe":
            self.trace("description",job["scene"],text=job["text"],answer=value)
            print("采图时的观察",value,flush=True)
            return
        if not unchanged(job["scene"],scene):
            if job["kind"]!="bind":
                self.trace("stale",scene,text=job["text"])
                print("实例已变化，已丢弃这次解释。",flush=True)
            return
        if job["kind"]=="bind":
            self.identities = value
            self.bound = keys(scene)
            self.retry_at = now+3.
            self.trace("register",scene,identities=[asdict(o) for o in self.identities])
        else:
            if value.task=="ask":
                self.pending = (job["text"],scene)
            elif value.executable:
                self.resolved = (job,value)
            self.trace("intent",scene,text=job["text"],reply=job.get("reply"),result=asdict(value))
            print("只读意图",json.dumps(asdict(value),ensure_ascii=False),flush=True)

    def command(self,text,scene):
        if not text:
            return
        if text.lower() in ("exit","quit","退出"):
            self.closed = True
        elif text=="/取消":
            self.pending = self.question = None
            self.cancelled = True
            if self.inflight and self.inflight["kind"]!="bind":
                self.inflight["cancelled"] = True
            print("已取消。",flush=True)
        elif text=="/状态":
            print("已核验",listing(self.identities),"，实机控制关闭。",flush=True)
        elif self.failed:
            print("模型不可用。",flush=True)
        elif self.question or (self.inflight and self.inflight["kind"]!="bind"):
            print("上一轮仍在处理，可以输入 /取消。",flush=True)
        else:
            self.question = (text,scene)

    def tick(self,rgb,scene,*,read_terminal=True):
        self.resolved = None
        self.cancelled = False
        now = monotonic()
        if self.bound!=keys(scene):
            self.identities = []
            self.bound = None
        self.receive(scene,now)
        if read_terminal and select.select([sys.stdin],[],[],0)[0]:
            line = sys.stdin.readline()
            if not line:
                self.closed = True
            else:
                self.command(line.strip(),scene)
        if self.closed or self.failed or self.inflight or not self.ready:
            return
        if keys(scene) and (self.bound is None or
                            (len(self.identities)<len(keys(scene)) and now>=self.retry_at)):
            self.submit("bind",rgb,scene)
            return
        if not self.question:
            return
        (text,original),self.question = self.question,None
        if text.startswith("/看图"):
            self.submit("describe",rgb,scene,text=text[3:].strip() or "画面里有什么？")
            return
        if not unchanged(original,scene):
            print("画面中的对象已变化，请重新输入。",flush=True)
            return
        reply = None
        if self.pending:
            (previous,context),self.pending = self.pending,None
            if not unchanged(context,scene):
                print("澄清已过期，请重新发出完整指令。",flush=True)
                return
            text,reply = previous,text
        self.submit("intent",rgb,scene,text=text,reply=reply,identities=self.identities)
