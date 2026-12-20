"""Read-only questions about the tracked board. Never reuse a previous pose or count."""
import re
import time

import numpy as np

if __package__:
    from .scene_planner import ASK, CONFLICT, LABELS, confirmed, mentioned_kinds
else:
    from scene_planner import ASK, CONFLICT, LABELS, confirmed, mentioned_kinds


# Observation tools and motion planning share the same per-frame evidence.
RECHECK = re.compile(r"再.{0,4}(?:看|查|确认|瞅|观察|检查|核实)|重新.{0,3}(?:看|查|识别)|(?:现在|这次|这回)呢")
INVENTORY = re.compile(r"几[件块个种只]|多少[件块个种只]|数量|还剩|几个|有啥|有什么|有哪些|"
                       r"看[到见]了?什么|看出什么|一个东西|同一[个件]|一样的吗|是一回事|数一数")
PRESENCE = re.compile(r"还在|还[有能]|在不在|有没有|有无|有.*[吗？?]|是否有|能否看|看得[到见]|看不[到见]|"
                      r"没[有了]|不见了|消失|拿走了|移走了|出现了|看[到见]了?|在吗|呢[？?。]*$")
SIZE = re.compile(r"尺寸|多高|多宽|多长|多大|长宽高|边长")
COMMAND = re.compile(r"移动|对准|指向|复位|开爪|闭爪|夹爪|机械臂|末端|抓|推|悬停|抬|下降|上移|下移|拿起|提起|递给|捡起|夹起")
STATUS = re.compile(r"夹爪|机械臂|末端|关节|到位|执行|完成|怎么|如何|为什么|如果|假设|假如")


def cube_observation(scene, *, location=False):
    """Explain current pixel evidence independently of registered 3D targets."""
    view = scene.get("cube_view") or {}
    boxes = view.get("boxes", [])
    if not boxes or any(o["candidate"] == "yellow_cube" for o in scene.get("objects", [])):
        return None
    if len(boxes) > 1:
        return f"画面中有 {len(boxes)} 个黄色候选，无法唯一确定方块。"
    if view.get("qwen_crop") != "yellow_cube":
        return "看到了黄色轮廓，尚未确认是方块。"
    msg = "看到了黄色方块。"
    if location:
        x,y,w,h = boxes[0]
        msg += f"图像框中心约为 ({x+w/2:.0f}, {y+h/2:.0f}) 像素。"
        if view.get("proxy"):
            xyz = (100*np.array(view["proxy"]["center_m"])).round(1).tolist()
            msg += f"按标称边长和轮廓估计，基座系中心 XYZ 约为 {xyz} cm，仅供显示。"
        else:
            msg += "本帧没有可靠的三维位置。"
    return msg


def corner_reason(scene):
    if not scene.get("fixed_reference"):
        return "相机固定参考还未稳定"
    return {"insufficient_vertices":"当前视角下可辨认的方块顶点不足",
            "weak_edges":"方块轮廓有遮挡或边缘不清晰",
            "ambiguous":"存在多个匹配的轮廓",
            "pose_rejected":"角点与三维几何不一致"}.get(
                (scene.get("cube_view") or {}).get("corner_status"), "物体角点定位还未通过")


def real_alignment_reply(question, scene, plan, reply, selection):
    """Report the selected instance and its downward hover target. No motion channel."""
    scene = scene or {}
    trace = dict(tool="real_alignment",selection=selection,control_valid=False)
    if not plan:
        view = cube_observation(scene) if mentioned_kinds(question)==["yellow_cube"] else None
        if view:
            return view + corner_reason(scene) + "，未下发动作。",trace
        return reply or "没有选中唯一目标，未下发动作。",trace
    hits = [o for o in confirmed(scene) if o["id"]==plan["object"]]
    if len(hits)!=1 or not scene.get("fixed_reference"):
        return "当前帧缺少唯一且已定位的目标，未下发动作。",trace
    item = hits[0]
    target = np.array(item["center_m"],float)
    target[2] += item["size_m"][2]/2 + plan["cm"]/100
    trace.update(object=item["id"],instance_id=item["instance_id"],target_m=target.tolist(),
                 path_clearance_verified=False)
    message = (f"已定位{LABELS[item['candidate']]}（{item['id']}）。夹爪朝下，目标在顶面正上方"
               f" {plan['cm']:g} cm，基座系 XYZ 约 {(target*100).round(1).tolist()} cm。")
    if __package__:
        from .twin.grasp_path import assess_hover
    else:
        from twin.grasp_path import assess_hover
    fit = assess_hover(target,(scene.get("payload") or {}).get("q_rad"))
    trace["endpoint"] = fit
    message += "终点逆解通过，尚未验证连续路径。" if fit["reachable"] else "终点逆解未通过。"
    return message + "本轮仅定位，未下发动作。",trace


def real_contact_reply(question, scene, *, policy=None, rgb=None):
    """Select the object and task. Joint planning happens in the local control process."""
    scene = scene or {}
    kinds = mentioned_kinds(question)
    ids = re.findall(r"(?:cube|parcel)-\d+", question)
    matched = [o for o in confirmed(scene) if (kinds or ids) and not CONFLICT.search(question)
               and (not kinds or o["candidate"] in kinds) and (not ids or o["id"] in ids)]
    if scene.get("fixed_reference") is False:
        matched = []
        observation = "底座和孔阵定位尚未稳定。"
    elif matched:
        observation = "已识别" + "、".join(f"{LABELS[o['candidate']]}（{o['id']}）" for o in matched) + "。"
    else:
        observation = "本帧未确认指定目标。"
    trace = dict(tool="real_contact_gate", reason="no_supported_request",
                 matched=[o["id"] for o in matched], reference=scene.get("reference_reason"),
                 control_valid=False)
    if kinds == ["yellow_cube"] and not matched and not CONFLICT.search(question):
        image_only = cube_observation(scene)
        if image_only:
            trace["reason"] = "image_only"
            return image_only + corner_reason(scene) + "，未下发动作。", trace
    if policy is not None and scene.get("fixed_reference") and confirmed(scene):
        if __package__:
            from .twin.language import Identity, Qwen
        else:
            from twin.language import Identity, Qwen
        from dataclasses import asdict
        objects = {o["instance_id"]:o for o in confirmed(scene) if "instance_id" in o}
        ids = [Identity(key, o["candidate"], o["bbox_xywh_px"][0]+o["bbox_xywh_px"][2]/2,
                        o["generation"]) for key,o in objects.items()]
        model = Qwen.from_policy(policy)
        decision = model.decide(question, rgb, ids)
        trace.update(decision=asdict(decision), calls=model.calls)
        if decision.task=="ask":
            return decision.question + "本轮未下发动作。",trace
        if decision.task=="hold" and decision.instance_id in objects:
            obj = objects[decision.instance_id]
            # This image selects an instance. The planner owns the current arm
            # state and IK, which may change while Qwen processes the image.
            if (obj["candidate"]!="yellow_cube" or decision.trigger!="now"
                    or decision.axis not in ("auto","y") or decision.cycles not in (0,1,2)):
                return observation+"当前支持拿起黄块并保持或左右往返一至两次。",trace
            trace.update(reason="requires_local_preflight",matched=[obj["id"]])
            task = "拿起并保持夹持" if not decision.cycles else f"拿起并晃动 {decision.cycles} 次"
            return f"已定位{LABELS[obj['candidate']]}（{obj['id']}）。目标为{task}，待本机检查路径。",trace
    return observation + "当前没有可执行的实机接触轨迹。本轮未下发动作。", trace


def scene_query(question, context):
    """Answer from the current verified instances. A previous topic is only a class name."""
    scene = context.get("scene_estimate")
    if not scene or scene.get("frame") != "z1_base" or STATUS.search(question):
        return None
    kinds = mentioned_kinds(question)
    ids = re.findall(r"(?:cube|parcel)-\d+", question)
    again = bool(RECHECK.search(question))
    previous = context.get("scene_topic")
    if again and not kinds and previous and 0 <= time.monotonic()-previous["time"] <= 120:
        kinds = previous["kinds"]
    location = bool(ASK.search(question))
    size = bool(SIZE.search(question))
    count = bool(INVENTORY.search(question))
    presence = bool(PRESENCE.search(question))
    if COMMAND.search(question) and not (presence or count or location):
        return None
    if not (again or count or (kinds or ids) and (presence or location or size)):
        return None
    if CONFLICT.search(question):
        return None
    objects = confirmed(scene)
    matched = [o for o in objects if (not kinds or o["candidate"] in kinds)
               and (not ids or o["id"] in ids)]
    unresolved = (len(objects) != len(scene["objects"]) or
                  scene.get("detection_status", scene.get("status")) in ("ambiguous", "acquiring"))
    topic = dict(kinds=kinds, time=time.monotonic())
    trace = dict(tool="scene_query", matched=[o["id"] for o in matched],
                 current=[o["id"] for o in objects], requested=kinds, recheck=again)
    if not ids and (not kinds or "yellow_cube" in kinds):
        image_only = cube_observation(scene, location=location)
        if image_only:
            trace["image_only"] = True
            if kinds == ["yellow_cube"] and size and scene["cube_view"].get("qwen_crop")=="yellow_cube":
                image_only += "模型标称尺寸为 5 × 5 × 5 cm。"
            if not kinds or len(kinds)>1:
                other = [LABELS[o["candidate"]] for o in objects]
                if other:
                    image_only += "还看到了" + "、".join(other) + "。"
            return image_only, None, topic, trace
    if scene.get("fixed_reference") is False:
        return "底座和孔阵定位尚未稳定，无法确认物体位置。", None, topic, trace
    if scene.get("status") == "board_missing":
        return "当前画面没能定位蓝板，无法判断物品是否在场。", None, topic, trace
    if ids and not matched:
        return "当前帧没有确认这个实例编号，不能沿用之前的位置。", None, topic, trace
    prefix = "重新看了当前帧，" if again else ""
    def label(o):
        return f"{LABELS[o['candidate']]}（{o['id']}）"
    if (location or size) and len(matched) == 1 and len(kinds) <= 1:
        obj = matched[0]
        focus = dict(id=obj["id"], candidate=obj["candidate"], time=time.monotonic())
        if size:
            dims = " × ".join(f"{100*v:g}" for v in obj["size_m"])
            if obj.get("size_source")=="nominal_model":
                return f"{label(obj)} 的模型标称尺寸为 {dims} cm。", None, topic, trace
            return f"{label(obj)} 的登记尺寸为 {dims} cm，来自实测记录。", None, topic, trace
        xyz = (np.array(obj["center_m"])*100).round(1).tolist()
        return (f"{prefix}{label(obj)} 中心在基座系 XYZ 约 {xyz} cm，来自未标定画面。",
                focus, topic, trace)
    summary = "、".join(map(label, objects))
    area = "当前画面中" if scene.get("position_source")=="grid_base_pnp" else "当前蓝板上"
    if not matched and kinds:
        target = "、".join(LABELS[k] for k in kinds)
        reply = f"{area}未{'确认' if unresolved else '检测到'}{target}。"
        if summary:
            reply += f"本帧确认了{summary}。"
    elif matched and len(kinds) == 1 and not count:
        reply = area+"能看到" + "、".join(map(label, matched)) + "。"
    else:
        reply = f"{area}确认了 {len(objects)} 个跟踪目标" + (f"，{summary}。" if summary else "。")
        missing = [name for k, name in LABELS.items() if not any(o["candidate"] == k for o in objects)]
        if missing and not unresolved:
            reply += "本帧未检测到" + "、".join(missing) + "。"
    if unresolved:
        reply += "还有待核实的检测，无法确定实际数量。"
    return prefix + reply, None, topic, trace
