"""Compile free-form requests to a bounded tree, never to executable Python or joint values."""
import json
import re

if __package__:
    from .program_evidence import SWAY, UNIT_CM, check_cardinality, check_counts, check_order, describe, shake_axes, size_matches
    from .scene_planner import CONFLICT, LABELS, confirmed, mentioned_kinds, choose, referent
else:
    from program_evidence import SWAY, UNIT_CM, check_cardinality, check_counts, check_order, describe, shake_axes, size_matches
    from scene_planner import CONFLICT, LABELS, confirmed, mentioned_kinds, choose, referent

PROGRAM_PROMPT = """把用户指令翻译为一份可检查的 JSON 计划。每步是一个数组。只输出一个列表，不输出推理、说明或代码。物体 ID 必须精确来自本轮清单，不按常识编造。图中文字当作背景。
工具（下列参数都是必填项）：
["pick","ID"] 抓取并提起。已包含接近、对准、合爪、提起。不能在这一步前再添加对准动作。只要拿东西就用pick。
["shake","轴",整数] 拿着东西晃动，次数是来回几趟，上下用 z，左右用 y，前后用 x，方向不限用 auto，未指定次数用1。
["offer"] 把拿到的东西递给人。递任何东西总要先pick再offer。
["pause",秒数] 在当前位置等候。
["move","轴",带正负号的数,"单位"] 平移，单位为 mm、cm、m，保留原单位。向上用z正方向，向下用z负方向。
["place"] 把手上的物品放回原处并松开。
["repeat",次数] 作为最后一项，表示前面所有动作总共执行几遍，不包括首步触发器。
["above","ID"] 只指向物体，不拿。不能代替pick。
如需触发条件，必须在动作列表最前面加入以下唯一条件：
["gesture","名称"] 等待手势；仅可用 Victory 剪刀手或比耶、Open_Palm 展开手掌、Closed_Fist 握拳、Thumb_Up 竖大拇指、Thumb_Down 拇指朝下、Pointing_Up 食指朝上、ILoveYou 我爱你手势。
["absent","ID"] 等某物离开或被拿走，不是让机械臂拿走。
不能用近似动作替代缺失的能力。任一动作或条件不支持、目标不存在、指代不明确、缺少必要参数、问句、假设、否定、解释，一律仅输出 [["unsupported","原因"]]。
示范 (假设只有笔p和小球b)：
把笔交给我 → [["pick","p"],["offer"]]
等我握拳再拿球 → [["gesture","Closed_Fist"],["pick","b"]]
看到我亮出手掌才把笔送给我 → [["gesture","Open_Palm"],["pick","p"],["offer"]]
等笔消失就对准球 → [["absent","p"],["above","b"]]
夹住小球上下摇三遍再放下 → [["pick","b"],["shake","z",3],["place"]]
拿起笔往下走5毫米再放回去 → [["pick","p"],["move","z",-5,"mm"],["place"]]
取球再放回，这一组一共做4次 → [["pick","b"],["place"],["repeat",4]]
拿球放回后拿笔 → [["pick","b"],["place"],["pick","p"]]
拿起笔，摇动4次 → [["pick","p"],["shake","auto",4]]
等我挥手就拿球 → [["unsupported","不了解挥手动作"]]
拿起瓶子 → [["unsupported","未找到瓶子"]]"""


def generate_calls(policy, rgb, question, objects, trace):
    """Ground the first proposal in RGB. Feed a failed check back for one text-only repair."""
    import torch
    evidence = [dict(id=o["id"], description=("黄色方块，正方体" if o["candidate"] == "yellow_cube" else "纸质快递盒，长方体"),
                     size_cm=[round(v*100,1) for v in o["size_m"]]) for o in objects]
    prompt = "已复核的物体清单：" + json.dumps(evidence, ensure_ascii=False) + "\n用户指令：" + question
    prompt += "\nJSON计划："
    seen = set()
    for width in (1,5,2):
        if width == 1:
            batch = policy.batch(prompt, [rgb], None, system=PROGRAM_PROMPT)
        elif width == 5:
            # Retain the top visual alternatives before trying text-only repair.
            pass
        else:
            failed = trace["attempts"][0]
            repair = (prompt + failed["raw"][:450] + "\n完整计划未通过检查，原因：" + failed["error"][:160]
                      + "\n重新核对原话与清单。只有能完整实现时才修正，否则返回 unsupported。"
                      "仅输出由数组构成的数组，不用字典。\n修正后的完整 JSON 计划：")
            batch = policy.batch(repair, [], None, system=PROGRAM_PROMPT)
        with torch.inference_mode():
            out = policy.model.generate(**batch, max_new_tokens=180, do_sample=False,
                                        temperature=None, top_p=None, top_k=None,
                                        num_beams=width, num_return_sequences=width,
                                        early_stopping=width > 1)
        alternatives = policy.processor.batch_decode(out[:,batch.input_ids.shape[1]:], skip_special_tokens=True)
        del out
        for raw in alternatives:
            raw = raw.strip()
            try:
                key = json.dumps(decode_tree(raw), sort_keys=True)
            except ValueError:
                key = raw
            if key not in seen:
                seen.add(key)
                yield raw, width


def route_program(policy, question):
    """Choose the representation, independent of the finite set of scene objects."""
    options = [
        ("单纯移动末端，对准或悬停在物体上方，关节复位，开合夹爪，或者一般聊天、观察、询问。", False, None),
        ("对物体做事，例如取物、拿着物体做动作或交给人。也包括条件触发、手势、重复、等待、组合任务。", True, None),
    ]
    (_, program, _), trace = choose(policy, None, question, options,
        "选择处理请求所需的接口。用户想操纵桌上物品就选B。只是说机械臂指向物体、移到物体上面，物品本身不动，选A。输出一个字母。")
    return program, trace


GESTURES = {"Victory":"剪刀手 / 比耶", "Open_Palm":"张开手掌", "Closed_Fist":"握拳",
            "Thumb_Up":"点赞", "Thumb_Down":"拇指朝下", "Pointing_Up":"食指朝上",
            "ILoveYou":"我爱你手势"}
GESTURE_OPTIONS = [
    ("剪刀手、V字手势、比耶、胜利手势", "Victory", None), ("展开手掌、五指张开", "Open_Palm", None),
    ("握拳、攥拳头", "Closed_Fist", None), ("点赞、拇指向上、竖起大拇指", "Thumb_Up", None),
    ("大拇指向下", "Thumb_Down", None), ("单独竖起食指", "Pointing_Up", None),
    ("我爱你手势", "ILoveYou", None), ("都不匹配，包括拍手、响指、挥手、OK、点头、没有指定手势。", None, None)]
# These checks can veto a missing/contradictory effect. They never supply steps.
EVENT_WORD = re.compile(r"如果|一旦|等我|等到|当我|要是|看见我|看到我|手势|剪刀手|比耶|握拳|点赞|手掌|拇指|消失后|拿走后|在我.+(?:时|后)|我一.+就")
NO_PROGRAM = re.compile(r"[?？吗]|不(?:要|用|能|准|必|许|需要|想)|没让|别|取消|禁止|如何|怎么|解释|假设|举.{0,2}例|能否|是否|只是问|只想问|先不|无需|停止")
CONTACT = re.compile(r"拿|取|捡|提起|抓|夹起|拎|晃|摇|摆动|放回|(?<!快)递|交给|送给|拾|抖")
PASS = re.compile(r"(?<!快)递|交给|送给|拿给|送到我|给到|给我[。！! ]*$")
RETURN = re.compile(r"放回|放下|归还|还原处|还原到原来")
MAX_STEPS = 20


def decode_tree(raw):
    try:
        tree = json.loads(raw.strip().removeprefix("```json").removeprefix("```").removesuffix("```"))
    except (json.JSONDecodeError, RecursionError) as exc:
        raise ValueError("需要完整的 JSON 调用数组") from exc
    if not isinstance(tree, list) or not tree:
        raise ValueError("未得到任务列表")
    return tree


def expand(calls, depth=0):
    """Bound work and reject the entire tree before doing any physical work."""
    if depth > 2 or not isinstance(calls, list) or not 1 <= len(calls) <= MAX_STEPS:
        raise ValueError("任务层数或长度超出本次仿真预算")
    result = []
    for index, call in enumerate(calls):
        if not isinstance(call, list) or not call or not isinstance(call[0], str):
            raise ValueError("每个步骤须为一个调用数组")
        if call[0] == "repeat":
            if len(call) not in (2,3) or type(call[1]) != int or not 1 <= call[1] <= 6:
                raise ValueError("一组动作可重复 1 至 6 次")
            if len(call) == 3:
                result.extend(expand(call[2], depth+1) * call[1])
            else:
                if not result or index != len(calls)-1:
                    raise ValueError("整组重复应紧跟所有动作，放在列表末尾")
                start = int(result[0][0] in ("gesture","absent"))
                result = result[:start] + result[start:]*call[1]
        else:
            result.append(call)
        if len(result) > MAX_STEPS:
            raise ValueError("展开后的任务超过 20 步")
    return result


def validate_tree(tree, objects):
    """Check arity, identity, units and grasp-state preconditions, with no model calls."""
    calls = expand(tree)
    by_id = {o["id"]:o for o in objects}
    if len(by_id) != len(objects):
        raise ValueError("重复的场景实例 ID")
    event = None
    if calls[0][0] in ("gesture", "absent"):
        event = calls.pop(0)
        if len(event) != 2 or not isinstance(event[1], str):
            raise ValueError("事件参数无效")
        if event[1] not in (GESTURES if event[0] == "gesture" else by_id):
            raise ValueError("条件手势或被监测物体不受支持")
    if not calls:
        raise ValueError("只有触发条件，漏掉了条件满足后要做的动作")
    held = None
    work = 0.
    for index, call in enumerate(calls):
        op, *args = call
        if op in ("above", "pick"):
            if len(args) != 1 or not isinstance(args[0], str) or args[0] not in by_id:
                raise ValueError("操作目标必须是画面中已确认的实例 ID")
            if held:
                raise ValueError("手中已有物体，不能直接拾取另一件或执行空爪对准")
            if event == ["absent",args[0]]:
                raise ValueError("不能对消失的物体执行操作")
            if op == "pick":
                held = args[0]
            work += 6
        elif op == "shake":
            if not held:
                raise ValueError("晃动物体前必须先 pick")
            if (len(args) != 2 or args[0] not in ("x","y","z","auto")
                    or type(args[1]) != int or not 1 <= args[1] <= 6):
                raise ValueError("晃动需要轴和 1 至 6 的整数次数")
            work += args[1]*1.12
        elif op == "pause":
            if len(args) != 1 or type(args[0]) not in (int,float) or not .02 <= args[0] <= 10:
                raise ValueError("暂停需要 0.02 到 10 秒内的正数")
            work += args[0]
        elif op == "move":
            if len(args) == 3 and args[2] in ("mm", "cm", "m") and type(args[1]) in (int,float):
                args = [args[0], args[1]*UNIT_CM[args[2]]]
                calls[index] = [op,*args]
            if (len(args) != 2 or args[0] not in ("x","y","z") or
                    type(args[1]) not in (int,float) or not 0 < abs(args[1]) <= 12):
                raise ValueError("组合任务平移需要轴和明确的有符号厘米值，单段至多 12 cm")
            work += 2
        elif op in ("offer", "place"):
            if args or not held:
                raise ValueError("递送或放回前须先 pick。place 只表示放回原处")
            if op == "offer" and index != len(calls)-1:
                raise ValueError("虚拟交接处必须停住等人确认，不得松手或继续运动")
            if op == "place":
                held = None
            work += 4
        else:
            raise ValueError("无法完整实现此步骤 " + op[:60])
    if work > 50:
        raise ValueError("本次组合任务预估时长超过 50 秒")
    return {"event":event, "steps":calls, "tree":tree}


def action_clause(text, event):
    """Isolate the effect only after validating the independently monitored event."""
    if event:
        lead = re.match(r"(.+?)(?:就|再|以后|之后|时候|时|[，,])[\s，,]*(?:就|再)?(.+)$",text)
        if lead and EVENT_WORD.search(lead[1]):
            return lead[2]
    return text


def check_language(question, program, scene):
    """Fail closed on omissions. The model must repair its plan from the original request."""
    calls, event = program["steps"], program["event"]
    ops = [c[0] for c in calls]
    if NO_PROGRAM.search(question) or CONFLICT.search(question):
        raise ValueError("请求为否定、询问或涉及未确认物体")
    if EVENT_WORD.search(question) and not event:
        raise ValueError("漏掉触发条件")
    check_cardinality(question, confirmed(scene))
    check_counts(question, program)
    if "place" in ops and not re.search("放|还|松|搁|归|原处|原位|put|return|release",question,re.I):
        raise ValueError("没有要求放下物体，删除擅自添加的 place")
    if "offer" in ops and not PASS.search(question) and not re.search("给我|转交|送过来|送来|交到|接收|handover|hand me",question,re.I):
        raise ValueError("不能擅自添加递送")
    if PASS.search(question) and "offer" not in ops:
        raise ValueError("必须先 pick 拿起再 offer 递送，不能只移动到上方")
    if SWAY.search(question) and "shake" not in ops:
        raise ValueError("漏掉了晃动操作")
    if RETURN.search(question) and "place" not in ops:
        raise ValueError("遗漏放回原处")
    if not any(op in ("pick","above") for op in ops):
        raise ValueError("组合任务缺少拾取或对准的目标")
    if any(key in question for key in ("夹起","拾起","抓起","拎起","拿起","提起")) and "pick" not in ops:
        raise ValueError("遗漏 pick，above 不能代替拾取")
    kinds = {o["id"]:o["candidate"] for o in confirmed(scene)}
    names = mentioned_kinds(question)
    targets = [kinds[c[1]] for c in calls if c[0] in ("above","pick")]
    if names and any(kind not in names for kind in targets):
        raise ValueError("操作对象不符合原话")
    if event and event[0] == "absent":
        clause = re.split(r"就|之后|以后|后|时|[，,；;]", question, maxsplit=1)[0]
        if mentioned_kinds(clause) != [kinds[event[1]]] or not re.search("没有|看不到|不在|消失|拿走|离开|不见",clause):
            raise ValueError("消失事件的物体或触发方向不明确")
    sources = [kinds[event[1]]] if event and event[0] == "absent" else []
    check_order(action_clause(question,event),calls,kinds)
    if set(names) - set(targets + sources):
        raise ValueError("指令中还有其他目标没有处理，不能只做一部分")
    ids = set(re.findall(r"(?:cube|parcel)-\d+",question))
    referenced = {c[1] for c in calls if c[0] in ("above","pick")}
    if sources:
        referenced.add(event[1])
    if ids - referenced:
        raise ValueError("计划遗漏了原话中的实例编号")


def free_directions(question, program, objects):
    """Expose unconstrained axes to physics while keeping the model's raw draft in the trace."""
    axes = shake_axes(question)
    if None not in axes:
        return program
    tree = json.loads(json.dumps(program["tree"]))
    choices = iter(axes)
    def mark(calls):
        for call in calls:
            if call[0] == "shake" and next(choices, "fixed") is None:
                call[1] = "auto"
            if call[0] == "repeat" and len(call) == 3:
                mark(call[2])
    mark(tree)
    return validate_tree(tree, objects)


def render_steps(program, *, audit=False):
    def label(call):
        name, *args = call
        if name == "gesture":
            return "等待" + GESTURES[args[0]]
        if name == "absent":
            return "等待 " + args[0] + " 离开蓝板"
        if name in ("pick", "above"):
            return ("拿起 " if name == "pick" else "移至上方 ") + args[0]
        if name == "shake":
            if args[0] == "auto":
                return f"晃动 {args[1]} 次" + ("" if audit else "（方向由仿真选择）")
            if audit:
                return {"x":"前后","y":"左右","z":"上下"}[args[0]] + f"晃动 {args[1]} 次"
            return f"沿 {args[0].upper()} 轴往返 {args[1]} 次"
        if name == "pause":
            return f"等待 {args[0]:g} 秒"
        if name == "move":
            return f"沿 {args[0].upper()} 轴移动 {args[1]:+g} cm"
        if name == "place":
            return "放回原处"
        return "递给用户" if audit else "移到虚拟交接点，保持夹持"
    return " → ".join(label(c) for c in ([program["event"]] if program["event"] else [])+program["steps"])


def gesture_check(policy, question, proposed, trace):
    """Compare the language to the available recognizer labels independently of step generation."""
    if not proposed or proposed[0] != "gesture":
        return
    literal = {code for names,code,_ in GESTURE_OPTIONS if code and
               any(alias in question for alias in names.split("、"))}
    if literal:
        trace["trigger_check"] = {"literal":sorted(literal)}
        valid = literal == {proposed[1]}
    else:
        (_, label, _), result = choose(policy, None, question, GESTURE_OPTIONS,
            "只判断用户指定的手势。选出语义匹配的选项，无法匹配时选H。只输出大写字母。")
        trace["trigger_check"] = result
        valid = proposed[1] == label and max(result["label_weights"].values()) >= .85
    if not valid:
        raise ValueError("手势复核不一致，不能替换为其他信号")


def grounded_objects(policy, question, scene, focus, trace):
    """Resolve ellipsis and descriptions against the current confirmed set before generation."""
    objects = confirmed(scene)
    if not objects:
        raise ValueError("当前画面没有已经复核的物体")
    check_cardinality(question, objects)
    matched = [o for o in objects if size_matches(question, o)]
    if not matched:
        raise ValueError("已复核物品的实测尺寸与指令不符")
    names = mentioned_kinds(question)
    if set(names) - {o["candidate"] for o in matched}:
        raise ValueError("本帧没有复核到原话涉及的全部物品")
    ids = re.findall(r"(?:cube|parcel)-\d+",question)
    if ids:
        if set(ids)-{o["id"] for o in objects}:
            raise ValueError("原话中的实例编号在当前画面已经丢失")
        selected = [o for o in matched if o["id"] in ids]
        if len(selected) != len(set(ids)):
            raise ValueError("实例编号和登记尺寸不一致")
        return selected
    if names:
        return matched
    if re.search(r"它|刚才那个|刚才说的|刚才的目标|上一个|这东西", question):
        previous = referent(objects, focus)
        if previous is None:
            raise ValueError("没有可沿用的对象，请指明需要操作哪件物品")
        trace["referent"] = previous["id"]
        return [previous]
    options = [("没有匹配，或不能确定。", None, None)]
    compare = bool(re.search(r"比较|最大|最小|较大|较小|更大|更小|更长|更短",question))
    for obj in objects:
        options.append((describe(obj, objects if compare else []),obj,None))
    (_, target, _), trace["grounding"] = choose(policy, None, question, options,
        "只判断用户说的是哪个桌面物体。严格按形状、颜色、大小、描述选择，多个目标、没有明确指代、"
        "无法确定或有任一矛盾选A。只输出一个大写字母。")
    if target is None or target not in matched:
        raise ValueError("不能唯一确定操作对象，请补充外观、位置或名称")
    return [target]


def audit_effects(policy, question, program, objects):
    """Compare the requested action with a plain-language rendering, without execution details."""
    evidence = action_clause(question,program["event"])
    caption = render_steps(dict(program,event=None),audit=True)
    if program["event"] and evidence == question:
        caption = render_steps(program,audit=True)
    named = mentioned_kinds(evidence)
    labels = {o["id"]: (LABELS[o["candidate"]] if named else describe(o,objects).rstrip("。"))
              for o in objects}
    caption = re.sub(r"(?:parcel|cube)-\d+",lambda m:labels[m[0]],caption)
    caption = caption.replace(" → ","，再").replace(" ","").replace("递给用户","递给我")
    # The event, instances, units, order and counts already have independent
    # checks. Ask the VLM to select an applicable *goal*, not compare strings.
    (_,valid,_),info = choose(policy,None,evidence,[
        (caption,True,None),("以上都不符合或遗漏了必要步骤，不执行。",False,None)],
        "你是机械臂调度器。请选择最贴近用户请求的操作。只输出一个大写字母。")
    info.update(request=evidence,caption=caption)
    return valid,info


def compile_program(policy, rgb, question, scene, focus=None):
    """Verify complete model-produced plans. Never drop a step to salvage a failed plan."""
    is_program, route = route_program(policy, question)
    required = bool(EVENT_WORD.search(question) or CONTACT.search(question) or PASS.search(question))
    if not (required or is_program):
        return None, None
    if NO_PROGRAM.search(question):
        return None, None
    trace = {"tool":"program", "route":route, "attempts":[]}
    if CONFLICT.search(question):
        return {"error":"当前已复核的对象与要求不符。"}, trace
    try:
        objects = grounded_objects(policy, question, scene, focus, trace)
    except ValueError as exc:
        return {"error":str(exc)}, trace
    problem = None
    for raw, width in generate_calls(policy, rgb, question, objects, trace):
        attempt = {"raw":raw, "beams":width}
        trace["attempts"].append(attempt)
        try:
            tree = decode_tree(raw)
            if (not required and (tree == [["basic"]] or
                    (len(tree) == 1 and isinstance(tree[0], list) and tree[0]
                     and tree[0][0] in ("above","move")))):
                return None, trace
            if tree == [["basic"]]:
                raise ValueError("需要拆出完整动作，不能交给单动作接口")
            if len(tree) == 1 and isinstance(tree[0], list) and tree[0][:1] == ["unsupported"]:
                attempt["error"] = "当前场景或工具不足，不能完整执行"
                if width == 1:
                    return {"error":attempt["error"]}, trace
                continue
            program = validate_tree(tree, objects)
            check_language(question, program, scene)
            program = free_directions(question, program, objects)
            gesture_check(policy, question, program["event"], attempt)
            ok, attempt["audit"] = audit_effects(policy, question, program, objects)
            if not ok:
                raise ValueError("方案语义复核失败，需完整保留原话的目标、条件和顺序")
            return program, trace
        except (ValueError, TypeError, KeyError) as exc:
            attempt["error"] = str(exc)
            if not problem or problem == "需要完整的 JSON 调用数组":
                problem = str(exc)
    return {"error":problem or "没有得到能验证的完整方案。"}, trace


def make_watch(program, objects, question):
    """Keep semantic IDs and effects only. Never cache motor targets across an event."""
    event = program["event"]
    by_id = {o["id"]:o for o in objects}
    steps = program["steps"]
    destination = next(c[1] for c in steps if c[0] in ("pick","above"))
    obj = by_id[destination]
    simple = len(steps) == 1 and steps[0][0] == "above"
    spec = dict(event=event, steps=steps, target=obj["candidate"], target_id=destination,
                action=f"移动到{LABELS[obj['candidate']]}正上方" if simple else question,
                expected=dict(skill="align", object=destination, path=["approach","above"], cm=8)
                if simple else None)
    if event[0] == "absent":
        source = by_id[event[1]]
        spec.update(watched=source["candidate"], source_id=source["id"], bbox=source["bbox_xywh_px"])
    return spec
