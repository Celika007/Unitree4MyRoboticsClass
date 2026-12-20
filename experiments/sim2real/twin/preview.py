"""One-way transfer of a confirmed, static camera layout into an isolated Z1 trial."""
from dataclasses import asdict
from datetime import datetime
import json
import multiprocessing as mp

import cv2
import numpy as np

from .dialogue import keys, unchanged, visible
from .evaluate import save
from .events import GestureSource, SceneWatch, gesture_fixture
from .experiment import Trial
from .language import parse
from .registration import Registry, Request, catalog
from .simulator import LOGS, Simulation, TABLE, specimen


def arrangement(table, scene):
    """Use measured instances and a current mat, never the last display pose."""
    listed = visible(scene)
    if (table.mat is None or not listed or len(listed)!=len(table.tracks) or
            {o["id"] for o in listed}!=set(table.tracks) or table.stamp!=scene["timestamp"]):
        raise ValueError("需要同一帧的固定机位、两条板边和全部目标强观测")
    camera = table.camera
    setup = dict(mat_center_m=table.mat.center,mat_yaw_rad=table.mat.yaw,
                 T_base_camera=camera.T_base_camera,
                 fovy_deg=np.rad2deg(2*np.arctan(camera.height/(2*camera.K[1,1]))))
    items = [specimen(o["id"],o["candidate"],1+i,*o["center_m"][:2],o["yaw_deg"])
             for i,o in enumerate(sorted(listed,key=lambda o:o["id"]))]
    return setup,items


def check_binding(scene, identities, decision):
    actual = sorted((o["id"],o["generation"],o["candidate"]) for o in visible(scene))
    known = sorted((i.instance_id,i.generation,i.label) for i in identities)
    if not actual or actual!=known or len(known)!=len(scene["states"]):
        raise ValueError("场景与本次语义注册不一致")
    return parse(json.dumps(asdict(decision)),[i.instance_id for i in identities])


class ObservedEvent:
    """Single-use receipt for a gesture checked against the source image sequence."""
    def __init__(self, request, rows):
        self.request = request
        self.rows = rows
        self.used = False

    def consume(self, request):
        if (self.used or self.request!=request or request.decision.trigger!="victory" or
                len(self.rows)<3 or not self.rows[-1]["trigger"]):
            return False
        stamps = np.array([r["stamp"] for r in self.rows],float)
        if (not np.isfinite(stamps).all() or not np.all((np.diff(stamps)>0)&(np.diff(stamps)<=.5))
                or any(r["trigger"] for r in self.rows[:-1])):
            return False
        consecutive = 0
        for r in reversed(self.rows):
            if r["recognized"]!="Victory" or not .65 <= r["score"] <= 1.:
                break
            consecutive += 1
        if consecutive<3 or stamps[-1]-stamps[-consecutive]<.25:
            return False
        self.used = True
        return True


def run_scene(prefix,setup,items,text,decision,*,width=640,evidence=None,
              sample=False,observed=(),render=False,viewer=False):
    """Only scene geometry and semantics are transferred. Always start at virtual HOME."""
    evidence = evidence or {}
    report = dict(offline=True,hardware_commands=0,calibrated=False,control_valid=False,
                  fixture=items,setup=setup,simulation_resolution=[width,width*3//4],
                  virtual_labels="fixture catalog",simulated_markers=True,
                  source=evidence,decision=asdict(decision),text=text,model=evidence.get("model"),
                  source_frame=evidence.get("file"),source_directory=evidence.get("input"),
                  reference_q_not_commanded=evidence.get("reference_q_not_commanded"),
                  real_semantics=evidence.get("identities",[]))
    if not decision.executable:
        report.update(status=decision.task,steps=0,physical_success=False)
    else:
        with Simulation(items,width=width,height=width*3//4,setup=setup) as sim:
            registry = Registry(sim.camera,catalog(items),support_z=TABLE)
            first = sim.image()
            registry.register(first,0.,resting=True)
            if registry.failures or decision.instance_id not in dict(registry.keys):
                report.update(status="registration",physical_success=False,steps=0,
                              failures=registry.failures)
            else:
                request = Request(decision,registry.keys,text)
                event = None
                if decision.trigger=="victory":
                    if observed:
                        event = ObservedEvent(request,observed)
                    elif sample:
                        event = gesture_fixture(request,registry,first)
                trial = Trial(sim,registry)
                trial.run(request,gesture=event)
                report.update(trial.save(prefix))
                report.update(simulated_initial_joints=trial.history[0][2][:7],
                              gesture_samples=event.rows if event else [],
                              gesture_source="observed" if observed else "fixture" if event else None)
    save(prefix.with_suffix(".json"),report)
    if report["status"]=="completed" and (render or viewer):
        from . import playback
        if render:
            playback.render(prefix)
        if viewer:
            playback.viewer(prefix)
    return report


def _worker(prefix, task):
    if "." in __package__:
        from ..model_lifecycle import follow_parent
    else:
        from model_lifecycle import follow_parent
    follow_parent()
    cv2.setNumThreads(1)
    try:
        result = run_scene(prefix,**task)
        ok = result.get("physical_success",False)
        print("纯仿真结果",result["status"],"物理判据",ok,prefix.with_suffix(".json"),flush=True)
    except Exception as exc:
        print("独立仿真未完成",str(exc),flush=True)


class Preview:
    """Main-process event gate. No image or robot transport is sent to the simulator."""
    def __init__(self, *, viewer=True, source="openmv", gesture_factory=GestureSource):
        self.viewer = viewer
        self.source = source
        self.gesture_factory = gesture_factory
        self.process = self.waiting = self.detector = None

    def close(self):
        self.waiting = None
        if self.detector is not None:
            self.detector.close()
            self.detector = None
        if self.process is not None:
            if self.process.is_alive():
                self.process.terminate()
            self.process.join(timeout=3)
            if self.process.is_alive():
                self.process.kill()
                self.process.join()
            self.process.close()
            self.process = None

    def launch(self, task):
        prefix = LOGS/"previews"/datetime.now().strftime("%Y%m%d-%H%M%S-%f")
        child = mp.get_context("spawn").Process(target=_worker,args=(prefix,task),daemon=True)
        child.start()
        self.process = child
        print("使用当前布局从虚拟 HOME 预演，现场继续只读。",flush=True)

    def step(self, dialogue, rgb, row, scene, table, *, still=False):
        if dialogue.cancelled:
            self.close()
            return
        if self.process is not None and not self.process.is_alive():
            if self.process.exitcode:
                print("独立仿真进程异常退出。",flush=True)
            self.close()
        try:
            if still and (self.waiting is not None or
                          (dialogue.resolved and dialogue.resolved[1].trigger!="now")):
                if self.waiting is not None:
                    self.close()
                print("录像已结束，无后续图像可验证手势，未触发预演。",flush=True)
                return
            self._advance(dialogue,rgb,row,scene,table)
        except (ValueError,OSError,RuntimeError,ImportError,cv2.error) as exc:
            self.close()
            print("未启动预演",str(exc),flush=True)

    def _advance(self, dialogue, rgb, row, scene, table):
        if dialogue.resolved:
            if self.waiting is not None or self.process is not None:
                print("上一轮预演尚未结束，本次不排队。可先输入 /取消。",flush=True)
                return
            job,d = dialogue.resolved
            d = check_binding(scene,job["identities"],d)
            if not unchanged(job["scene"],scene) or not d.executable:
                return
            watch = None
            if d.trigger=="victory":
                self.detector = self.gesture_factory()
                label = next(x.label for x in job["identities"] if x.instance_id==d.instance_id)
                spec = dict(event=["gesture","Victory"],target=label,target_id=d.instance_id)
                watch = SceneWatch(spec,row["t"],gesture_source=self.detector)
                print("等待后续相机帧中的剪刀手，仅触发仿真。输入 /取消 可撤销。",flush=True)
            self.waiting = (job,d,scene,watch,[])
            if watch is not None:
                return
        if self.waiting is None:
            return
        job,d,initial,watch,observed = self.waiting
        if not unchanged(initial,scene):
            raise ValueError("目标移动、遮挡或重新注册，请重新发出指令")
        check_binding(scene,job["identities"],d)
        setup,items = arrangement(table,scene)
        if watch is not None:
            sample = dict(status="observed",frame="z1_base",timestamp_monotonic=row["t"],
                          objects=visible(scene))
            triggered = watch.advance(sample,rgb,row["t"])
            observed.append(dict(stamp=row["t"],recognized=watch.gesture_label,
                                 score=watch.confidence,trigger=triggered))
            if not triggered:
                return
        evidence = dict(input=self.source,stamp=row["t"],file=row.get("file"),model=dialogue.size,
                        keys=keys(scene),identities=[asdict(x) for x in job["identities"]],
                        reply=job.get("reply"),reference_q_not_commanded=row["q"])
        self.close()
        self.launch(dict(setup=setup,items=items,text=job["text"],decision=d,observed=observed,
                         viewer=self.viewer,evidence=evidence))
