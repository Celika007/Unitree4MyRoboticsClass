"""Audit recorded OpenMV frames. Reuse measured placement only in isolated simulations."""
import argparse
import hashlib
from collections import Counter
from dataclasses import asdict
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np

from .evaluate import save, stats
from .monitor import Mirror, annotated, recording
from .rig import LAYOUT, REFERENCE, estimate_camera, locate_mat, read, set_projection
from .simulator import LOGS
from .preview import arrangement, check_binding, run_scene
from .tabletop import Tabletop, cuboid_pose


DEFAULT = LOGS/"live-20261217"/"measured"


def wrist_check(path, mirror, camera, reference):
    """Validate a manual side-pivot pixel only in the exact annotated exposure."""
    label = reference.get("wrist_check")
    if not label or path.name!=label["file"]:
        return None
    if hashlib.sha256(path.read_bytes()).hexdigest()!=label["sha256"]:
        return None
    pivot = mirror.data.body("gripperMover")
    xyz = pivot.xpos+pivot.xmat.reshape(3,3) @ label["gripperMover_local_m"]
    uv = camera.project(xyz[None])[0]
    delta = uv-label["manual_uv"]
    return dict(file=path.name,manual_uv=label["manual_uv"],projected_uv=uv,
                predicted_minus_manual_px=delta,error_px=np.linalg.norm(delta),
                used_for_fit=False,feature="manual approx. visible gripper side pivot")


def sensitivity(path, mirror, reference, camera):
    """Counterfactual focal lengths on one hand-annotated exposure, not a calibration."""
    if wrist_check(path,mirror,camera,reference) is None:
        return None
    layout = read(LAYOUT)
    rows = []
    for scale in (.9,.95,1.,1.05,1.1):
        K = camera.K.copy()
        K[0,0] *= scale
        K[1,1] *= scale
        trial = dict(scale=scale,focal_x_px=K[0,0],centres_mm={})
        rows.append(trial)
        try:
            c,report = estimate_camera(mirror.model,reference,layout,
                dict(K=K,D=camera.dist,size=[camera.width,camera.height]))
            mat = locate_mat(c,reference["edges"],layout)
            trial.update(rms_px=report["rms_px"],skew_deg=mat.skew_deg,
                         wrist_px=wrist_check(path,mirror,c,reference)["error_px"])
            for name,obj in reference["objects"].items():
                size = layout["object_sizes_m"][obj["candidate"]]
                pose = cuboid_pose(c,obj["uv"],size,layout["operation_surface_z_m"])
                if pose:
                    trial["centres_mm"][name] = 1000*pose.resting.T_base_object[:3,3]
        except ValueError as exc:
            trial["rejected"] = str(exc)
    return dict(file=path.name,description="Vary fx and fy together. No fitting to the wrist or items.",
                control_valid=False,selected_focal_length=None,trials=rows)


def summarize_items(scenes, key):
    states = [s["states"][key] for s in scenes]
    measurements = [s["observations"].get(key,{}) for s in scenes]
    objects = [o for s in scenes for o in s["objects"] if o["id"]==key and o["measured"]]
    result = dict(states=Counter(s["visibility"] for s in states),
                  searches=Counter(m["scope"] for m in measurements if m),
                  generations=sorted({o["generation"] for o in objects}),measured=len(objects),
                  pnp_pixels=stats([m["rms_pnp_px"] for m in measurements if "rms_pnp_px" in m]),
                  supported_pixels=stats([o["rms_px"] for o in states if o.get("rms_px") is not None]))
    if not objects:
        return result
    positions = np.array([o["center_m"] for o in objects])*1000
    camera_positions = np.array([m["T_camera_object"][:3,3] for m in measurements
                                 if "T_camera_object" in m])*1000
    result.update(median_xyz_base_mm=np.median(positions,axis=0),range_xyz_mm=np.ptp(positions,axis=0),
                  median_xyz_camera_mm=np.median(camera_positions,axis=0),
                  edge_distance_mm={edge:stats([o["edge_mm"][edge] for o in objects if "edge_mm" in o])
                                    for edge in ("arm","camera")})
    return result


def side_by_side(mirror, rgb, scene, path):
    real = annotated(rgb,scene)
    rendered = mirror.render()
    for picture,text in ((real,"OpenMV  /  natural landmarks"),(rendered,"MuJoCo  /  received q1-q7")):
        cv2.rectangle(picture,(0,0),(639,30),(18,27,39),-1)
        cv2.putText(picture,text,(10,21),0,.58,(136,240,217),1,cv2.LINE_AA)
    if not cv2.imwrite(str(path),np.hstack([real,rendered])[:,:,::-1]):
        raise OSError("保存对照帧失败")


def audit(directory,output,*,intrinsics=None,align_fixture=False):
    directory,output = Path(directory),Path(output)
    output.mkdir(parents=True,exist_ok=True)
    mirror = Mirror(LAYOUT)
    table = Tabletop(mirror.model,intrinsics=intrinsics,align_fixture=align_fixture)
    set_projection(mirror.model,table.camera)
    data = read(directory/"frames.json")
    reference = read(REFERENCE)
    held_out = None
    scenes,elapsed,checks = [],[],[]
    best = -1
    for rgb,row in recording(directory):
        start = perf_counter()
        scene = table.update(rgb,row["t"])
        elapsed.append(1000*(perf_counter()-start))
        mirror.set_table(table)
        err = mirror.update(row,scene)
        if err is not None:
            checks.append(err)
        valid = row["q"] is not None
        if valid and held_out is None and not align_fixture:
            held_out = wrist_check(directory/row["file"],mirror,table.camera,reference)
            if held_out:
                save(output/"sensitivity.json",sensitivity(directory/row["file"],mirror,
                                                           reference,table.camera))
        scene.update(file=row["file"],paired=valid,skew_ms=row["age_ms"],controller_fk=err)
        scenes.append(scene)
        if valid:
            score = sum(int(o["measured"]) for o in scene["objects"])*2+int(table.mat is not None)
            if score>best:
                side_by_side(mirror,rgb,scene,output/"pair.png")
                best = score
                preview = row["file"]
    if not scenes:
        raise ValueError("空录像")
    result = dict(source_directory=directory.name,hardware_commands=0,rig=table.rig,
        input=data["meta"],frames=len(scenes),paired=sum(s["paired"] for s in scenes),
        first_q_deg=next((np.rad2deg(r["q"]) for r in data["rows"] if r["q"] is not None),None),
        held_out_wrist=held_out,
        fk_same_packet={k:stats([r[k] for r in checks]) for k in ("hinge_mm","orientation_deg")},
        raw_reference_valid=sum(s["raw_reference"] for s in scenes),
        alignment_enabled=align_fixture,reference_valid=sum(s["fixed_reference"] for s in scenes),
        edges_valid=sum(s["mat_skew_deg"] is not None for s in scenes),
        departure_from_square_deg=stats([s["mat_skew_deg"] for s in scenes if s["mat_skew_deg"] is not None]),
        processing_ms=stats(elapsed),snapshot=preview if best>=0 else None,
        items={k:summarize_items(scenes,k) for k in table.tracks},
        absolute_accuracy_verified=False,calibrated=False,control_valid=False)
    save(output/"observations.json",scenes)
    save(output/"summary.json",result)
    print(directory.name,result["frames"],"帧，配对",result["paired"],"相机参考检查",result["reference_valid"])
    for k,item in result["items"].items():
        print(k,item["states"],"有效观测",item["measured"],"距边估计 (mm)",item.get("edge_distance_mm"))
    return result


def snapshot(directory,intrinsics=None,align_fixture=False):
    """Use a paired observation with a complete current inventory, never a prediction."""
    mirror = Mirror(LAYOUT)
    table = Tabletop(mirror.model,intrinsics=intrinsics,align_fixture=align_fixture)
    for rgb,row in recording(directory):
        s = table.update(rgb,row["t"])
        if (row["q"] is None or not s["fixed_reference"] or table.mat is None or
                len(s["objects"])!=len(table.tracks) or not all(o["measured"] for o in s["objects"])):
            continue
        return rgb,row,s,*arrangement(table,s)
    raise ValueError("没有同时具备七轴反馈、两条板边及两个物体强观测的录像帧")


def simulate(directory, output, *, model=None, width=640, render=False, intrinsics=None,
             question=None, answer=None, gesture_sample=False, viewer=False, align_fixture=False):
    """Static layout transfer. A free question never receives a benchmark's expected answer."""
    from .language import Decision
    from .dialogue import confirmed, interpret, keys
    rgb,row,scene,setup,items = snapshot(directory,intrinsics=intrinsics,align_fixture=align_fixture)
    identities = confirmed(model,rgb,scene) if model is not None else []
    if model is not None and len(identities)!=len(items):
        raise ValueError("Qwen 没有确认所有可见实例")
    evidence = dict(input=Path(directory).name,file=row["file"],stamp=row["t"],alignment=scene["alignment"],
                    model=None if model is None else model.size,reference_q_not_commanded=row["q"],
                    keys=keys(scene),identities=[asdict(o) for o in identities])
    tasks = (("hover","把夹爪指向黄色方块",Decision("above","I1")),
             ("cube","把黄色小方块拿起来晃两下",Decision("hold","I1",cycles=2)),
             ("parcel","如果我出剪刀手就拿快递盒递给我",Decision("present","I2","victory")))
    if question is not None:
        if model is None or not question.strip():
            raise ValueError("请提供指令和可用的 Qwen 模型")
        tasks = (("goal",question,None),)
    rows = []
    for name,text,expected in tasks:
        decision = expected if model is None else interpret(model,text,rgb,identities)
        if model is not None:
            check_binding(scene,identities,decision)
        if expected is not None and decision!=expected:
            rows.append(dict(name=name,status="mismatched_declaration",decision=asdict(decision)))
            continue
        if question is not None:
            if decision.task=="ask" and answer:
                evidence.update(clarification=asdict(decision),reply=answer)
                decision = interpret(model,text,rgb,identities,reply=answer)
                check_binding(scene,identities,decision)
            print("实拍意图",asdict(decision),flush=True)
        report = run_scene(output/name,setup,items,text,decision,width=width,evidence=evidence,
                           sample=expected is not None or gesture_sample,render=render,viewer=viewer)
        fields = ("status","physical_success","simulated_s","steps","hover_error_mm","peak_rise_mm",
                  "bilateral_samples","carried_samples","peak_to_peak_mm","scale_retries","scale_recoveries")
        entry = {k:report[k] for k in fields if k in report}
        rows.append(dict(name=name,**entry))
        print(name,entry,flush=True)
    save(output/"summary.json",dict(trials=rows,hardware_commands=0,
         language_calls=model.calls if model is not None else [],setup=setup,objects=items))
    print("离线结果",output/"summary.json")
    return rows


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input",type=Path,default=DEFAULT)
    p.add_argument("--out",type=Path)
    p.add_argument("--intrinsics",type=Path)
    p.add_argument("--align-fixture",action="store_true",help="用底座与固定孔阵重估相机位姿，仅作预览")
    p.add_argument("--simulate",action="store_true")
    p.add_argument("--question",help="使用录像中完整的桌面布局，预演一条自然语言指令")
    p.add_argument("--answer",help="只有模型追问时才会使用的回复")
    p.add_argument("--gesture-sample",action="store_true",help="为条件指令提供离线手势样本")
    p.add_argument("--viewer",action="store_true",help="在原生窗口回放完成的虚拟动作")
    p.add_argument("--model",choices=("2b","4b"))
    p.add_argument("--width",type=int,choices=(640,1280),default=640)
    p.add_argument("--render",action="store_true")
    args = p.parse_args(argv)
    cv2.setNumThreads(1)
    if args.question is not None:
        args.simulate = True
        args.model = args.model or "4b"
    elif args.answer or args.gesture_sample:
        p.error("--answer 和 --gesture-sample 仅用于 --question")
    if not args.simulate and (args.model or args.render or args.viewer):
        p.error("使用 --simulate 运行纯仿真任务")
    suffix = "-aligned" if args.align_fixture else ""
    output = args.out or args.input.parent/(args.input.name+suffix+"-audit")
    if args.simulate:
        from contextlib import nullcontext
        from .language import local_model
        directory = args.out or args.input.parent/f"sim-{args.input.name}{suffix}-{args.model or 'demo'}-{args.width}"
        if args.question is not None and not args.out:
            from datetime import datetime
            directory = LOGS/"previews"/datetime.now().strftime("%Y%m%d-%H%M%S-%f")
        with (local_model(args.model) if args.model else nullcontext(None)) as model:
            simulate(args.input,directory,model=model,width=args.width,render=args.render,
                     intrinsics=args.intrinsics,question=args.question,answer=args.answer,
                     gesture_sample=args.gesture_sample,viewer=args.viewer,align_fixture=args.align_fixture)
    else:
        audit(args.input,output,intrinsics=args.intrinsics,align_fixture=args.align_fixture)


if __name__=="__main__":
    main()
