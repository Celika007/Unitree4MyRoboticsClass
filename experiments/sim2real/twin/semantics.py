"""Field-wise constrained decoding of a declarative request. No robot commands."""
import re

if "." in __package__:
    from ..scene_planner import CONFLICT, mentioned_kinds
else:
    from scene_planner import CONFLICT, mentioned_kinds


OUTCOME = "用户要求的最终目的是什么？忽略手势条件、晃动。A 指向物体，夹爪停在上方。B 仅拿起或抓住，不要求交给别人。C 给我、递过来、送到我手中。D 放回原位。E 未要求执行、不要动、闲聊或其他。例：“抓一下纸箱”选B，“指着积木”选A，“晃三下再放回去”选D，“递过来”选C。"
FINAL = "请识别用户希望物体最后在哪里。A 仍在桌上，仅移动机械臂指向或悬停。B 只抓起物品，在手里。C 送给人。D 再放回原位。E 未要求任何动作。只选最终效果，忽略手势和晃动要求。"
WHEN = "用户是否要求等待触发条件？A 没有需要等待的前提。B 必须看到V手势或剪刀手才开始。C 需要等待其他事件才开始。例：“点头后请举起积木”选C，“抓起积木再放回”选A。"
REPEAT = "原话要求把物体摇晃或抖动几下？A 不需要摇晃 B 一次 C 两次 D 三次 E 四次 F 其他。例：“拿走那个盒子”选A，“拿起转一圈”选A，“请夹起抖四下”选E，“晃一晃”选B。"
AXIS = "有没有指定振荡方向？A 没有指定晃动方向。B 明说左右晃。C 明说上下晃。D 明说前后晃。例：“摇摆几下”选A，“来回上下晃动”选C。"
OSCILLATION = "判断是否有摇摆或晃动的动作。A 没有描述晃动这一动作。B 明确要晃、摇或者抖。例：“举起来给我”选A，“晃动之后放下”选B。"
CONTROLLER = "用户希望用哪种低层控制方案？A 未指定或自动。B MPC：模型预测控制，慢而精、静态抓取、平稳、精确。C MPPI：采样预测控制，快而不精、动态追踪、实时、快速响应。例：“慢而精地静态抓取”选B，“快而不精地动态追踪”选C，“用MPPI”选C，“用MPC”选B，未提及选A。"
HORIZON = "用户是否指定预测窗口或时域长度？A 未指定 B 10步 C 12步 D 16步 E 20步。例：“窗口设为16步”选D，“预测远一点”选E，“窗口短一点”选B，未提及选A。若用户要求自行选择参数，按快/慢、动态/静态、精度描述选一项。"
RATE = "用户是否指定控制或计算频率？A 未指定 B 10Hz C 20Hz D 30Hz E 40Hz。例：“频率30Hz”选D，“算得快一点”选D，“计算慢一点”选B，未提及选A。若用户要求自行选择参数，实时/快速选高，平稳/精确选低。"
SAMPLES = "用户是否指定MPPI采样数量？A 未指定 B 32 C 64 D 128 E 256。例：“采样256”选E，“采样多一点”选E，“采样少一点”选C，未提及选A。若用户要求自行选择参数，精度要求高选多，求快选少。"
NOT_REQUESTED = re.compile(r"不要|不许|不用|别动|取消|不需要|别碰|别去|能否|是否|如何|为什么|怎么|"
                           r"描述|介绍|看一看|告诉我|解释|识别|说说|有几个|什么颜色|检查一下|"
                           r"请问|哪里|在哪|多大|几厘米|[？?]|停止|暂停|don't|do not",re.I)
UNREPRESENTED = re.compile(r"\d+\s*(?:cm|mm|m\b)|[秒圈°]|厘米|毫米|每秒|半径|角速度|转速|响指|"
                           r"(?:里|里头|里面|之中|内部|内)的|从.{1,10}(?:中|里|内)取|内容物|"
                           r"[\d一二两三四五六七八九十百]度|推|拉开|拆|撕|绕|旋转|切割|倒出|画[个圆线]",re.I)
VICTORY = re.compile(r"剪刀手|比耶|比\s*[Vv]|[Vv]\s*(?:字|手势)|胜利手势|✌")
CONDITIONAL = re.compile(r"如果|假如|倘若|看到我|看见我|等我|听到|收到信号|等到|一旦|直到|除非|当我|待我|"
                         r"在[^，,。]{1,26}(?:之前|以前|前(?=保持|等待|先|[，,]))|保持原状")
# Power and calibration requests cannot be represented by tabletop tasks.
MAINTENANCE = re.compile(r"上电|断电|通电|开机|编码器|标定|回零|归零|零位|[0０]位|回原点|"
                         r"(?<!放)回到原位|复位|back\s*to\s*start|startflat|\bhome\b", re.I)
PREFIX = re.compile(r"^(?:如果|若|等|等到|当|在|看到|看见|看|一旦)?(?:我|你|用户|检测到|看到|看见|出|做出|一个|手势|\s)*$")
AFTER = re.compile(r"^(?:手势|以后|之后|后|时|的时候|再|就|才|请|[\s，,：:])+")
SHAKE = re.compile(r"晃|摇|摆动|抖|往返|shake|oscillat",re.I)
COUNTS = re.compile(r"([+-]?\d+(?:\.\d+)?|[零一二两三四五六七八九十百]+)\s*(?:下|回|次|遍)")
DIRECTIONS = {"左右":"y","上下":"z","前后":"x"}
NON_SPECIFIC = re.compile(r"它|这[个件]|那[个件]|东西|物品|物体|一样|一个|那个|那个谁|那个啥")
SPATIAL = re.compile(r"左|右|中间|远|近|旁边|第[一二三四\d]|[大扁长矮高小]的")
POSITIONING = re.compile(r"指向|朝下|向下|对准|对着|悬停|上方|上面|上头|正上|瞄准|对齐")

# ---- Control-scheme routing ------------------------------------------------
# These cues only steer the explicit controller registry. They never grant
# motion or bypass the geometry and evidence checks of the selected controller.
MPC_NAME = re.compile(r"(?<![A-Za-z])mpc(?![A-Za-z])|模型预测", re.I)
MPPI_NAME = re.compile(r"(?<![A-Za-z])mppi(?![A-Za-z])|采样预测", re.I)
FAST_CUE = re.compile(r"快而不精|快速|更快|加快|速度快|快一点|快些|动态|追踪|跟踪|实时|"
                      r"粗略|低精度|不求精确|响应快|fast|rough|track", re.I)
PRECISE_CUE = re.compile(r"慢而精|慢速|慢一点|慢些|慢慢|精确|精准|高精度|平稳|稳定|稳一点|"
                         r"精细|细致|轻柔|静态|抓取|夹取|precise|slow|static", re.I)
CONTROL_CUE = re.compile(r"(?<![A-Za-z])mppi(?![A-Za-z])|(?<![A-Za-z])mpc(?![A-Za-z])|模型预测|采样预测|控制(?:方案|策略|器|方式)?|"
                         r"动态|追踪|跟踪|实时|快速|快而不精|慢而精|慢速|更快|加快|快一点|快些|"
                         r"慢一点|慢些|算得|精确|精准|平稳|稳定|稳一点|"
                         r"精细|粗略|低精度|高精度|静态|抓取|夹取|窗口|滑窗|时域|预测(?:窗口|步|长度)?|"
                         r"频率|hz|赫兹|采样|样本", re.I)
PARAM_CUE = re.compile(r"窗口|滑窗|时域|预测(?:窗口|步|长度|距离)|频率|hz|赫兹|采样|样本|温度|"
                       r"horizon|samples|周期|算得|计算(?:快|慢|频率)", re.I)


def explicit_controller(text):
    mpc, mppi = bool(MPC_NAME.search(text)), bool(MPPI_NAME.search(text))
    if mpc and mppi:
        return "conflict"
    if mppi:
        return "mppi"
    if mpc:
        return "mpc"
    return None


def controller_from_language(text):
    """Return mppi/mpc only for an unambiguous textual cue; otherwise None."""
    explicit = explicit_controller(text)
    if explicit:
        return explicit
    fast, precise = bool(FAST_CUE.search(text)), bool(PRECISE_CUE.search(text))
    if fast and not precise:
        return "mppi"
    if precise and not fast:
        return "mpc"
    return None


def _int_param(text, pattern, low, high, label):
    match = re.search(pattern, text, re.I)
    if not match:
        return None
    value = int(match.group(1))
    if not low <= value <= high:
        raise ValueError(f"{label} {value} 超出允许范围 {low}..{high}")
    return value


def extract_params(text):
    """Extract explicitly requested or qualitative controller parameters."""
    params = {}
    horizon = _int_param(text, r"(?:滑窗|窗口|预测(?:时域|步数|长度|窗口)?|时域|horizon)\s*"
                               r"(?:设为|设置|设成|设|为|成|到|调成|调为|=|：|:|\s)*(\d{1,2})\s*(?:步|steps?)?",
                         4, 24, "预测窗口")
    if horizon is None and re.search(r"(?:窗口|滑窗|时域|预测)[^，。;；]{0,8}(?:大|长|远|加长|放大)", text):
        horizon = 20
    if horizon is None and re.search(r"(?:窗口|滑窗|时域|预测)[^，。;；]{0,8}(?:小|短|近|缩短)", text):
        horizon = 10
    if horizon is not None:
        params["horizon"] = horizon

    rate = _int_param(text, r"(?:控制|计算|规划|更新)?频率\s*"
                            r"(?:设为|设置|设成|设|为|成|到|调成|调为|=|：|:|\s)*(\d{1,2})\s*(?:hz|赫兹)?",
                      10, 40, "控制频率")
    if rate is None:
        rate = _int_param(text, r"(\d{1,2})\s*(?:hz|赫兹)", 10, 40, "控制频率")
    if rate is None and re.search(r"(?:频率|算得|计算)[^，。;；]{0,8}(?:高|快|提升|提高|加快)", text):
        rate = 30
    if rate is None and re.search(r"(?:频率|算得|计算)[^，。;；]{0,8}(?:低|慢|降低|减少)", text):
        rate = 10
    if rate is not None:
        params["control_hz"] = rate

    samples = _int_param(text, r"(?:采样数?|样本数?|samples?)\s*"
                               r"(?:设为|设置|设成|设|为|成|到|调成|调为|=|：|:|\s)*(\d{1,4})",
                         32, 256, "采样数")
    if samples is None and re.search(r"(?:采样|样本)[^，。;；]{0,8}(?:多|增加|充分|大)", text):
        samples = 256
    if samples is None and re.search(r"(?:采样|样本)[^，。;；]{0,8}(?:少|减少|小)", text):
        samples = 64
    if samples is not None:
        params["samples"] = samples

    temperature = re.search(r"(?:温度|探索)[^\d]{0,6}(\d+(?:\.\d+)?)", text)
    if temperature:
        value = float(temperature.group(1))
        if not 0.1 <= value <= 5.0:
            raise ValueError("温度超出允许范围 0.1..5.0")
        params["temperature"] = value
    return params


def choose_controls(text, slots):
    """Combine Qwen's categorical slots with deterministic textual guards."""
    controller = ("auto", "mpc", "mppi")[min(int(slots.get("controller", 0)), 2)]
    if not CONTROL_CUE.search(text):
        return "auto", {}
    explicit = explicit_controller(text)
    if explicit == "conflict":
        raise ValueError("同时提到了 MPC 和 MPPI，请确认使用哪一种控制方案")
    rule_controller = controller_from_language(text)
    if rule_controller is not None:
        controller = rule_controller
    params = {}
    h_index = int(slots.get("horizon", 0))
    r_index = int(slots.get("rate", 0))
    s_index = int(slots.get("samples", 0))
    horizon = (10, 12, 16, 20)[h_index - 1] if 1 <= h_index <= 4 else None
    rate = (10, 20, 30, 40)[r_index - 1] if 1 <= r_index <= 4 else None
    samples = (32, 64, 128, 256)[s_index - 1] if 1 <= s_index <= 4 else None
    if horizon is not None and PARAM_CUE.search(text):
        params["horizon"] = horizon
    if rate is not None and PARAM_CUE.search(text):
        params["control_hz"] = rate
    if samples is not None and PARAM_CUE.search(text):
        params["samples"] = samples
    rule_params = extract_params(text)
    if rule_params:
        # Explicit or qualitative textual parameters are authoritative.
        params = dict(rule_params)
        if "samples" in params and controller == "auto":
            controller = "mppi"
    if controller in ("auto", "mpc"):
        params = {k: v for k, v in params.items() if k in ("horizon", "control_hz")}
    return controller, params


def verify_controls(text, decision):
    """Check that the declarative fields agree with unambiguous wording."""
    explicit = explicit_controller(text)
    if explicit == "conflict":
        return "同时提到了 MPC 和 MPPI，请确认使用哪一种控制方案"
    if explicit and decision.controller != explicit:
        return "控制方案名称与所选方案不一致"
    rule_controller = controller_from_language(text)
    if rule_controller is not None and decision.controller != rule_controller:
        return "控制方案与描述的动态/静态或快/慢要求不一致"
    rule_params = extract_params(text)
    for key, value in rule_params.items():
        if decision.params.get(key) != value:
            return f"控制参数 {key} 与话中要求不一致"
    return None


def questions(items):
    """Object names and order come from the current visual registry."""
    letters = "ABCDEFGH"
    n = len(items)
    if not 1<=n<=6:
        raise ValueError("当前候选数超出可核验范围")
    choices = " ".join(f"{letters[i]} {name}" for i,name in enumerate(items))
    target = (f"从原话找到唯一想操作的物体，按画面从左向右列出。{choices} "
              f"{letters[n]} 未指定明确对象，必须追问 {letters[n+1]} 物体不存在或有多个要操作的物体。"
              f"例：“递给我那个包裹”选{letters[items.index('棕色快递盒')] if '棕色快递盒' in items else letters[n+1]}；"
              f"“把积木拿来”选{letters[items.index('黄色小方块')] if '黄色小方块' in items else letters[n+1]}；"
              f"“给我这个”“举起来”“把它放那”选{letters[n]}；“抬起水壶”选{letters[n+1]}。")
    return {"instance_id":(target,n+2),"task":(OUTCOME,5),"trigger":(WHEN,3),
            "cycles":(REPEAT,6),"axis":(AXIS,4),"oscillation":(OSCILLATION,2),
            "final":(FINAL,5),"controller":(CONTROLLER,3),"horizon":(HORIZON,5),
            "rate":(RATE,5),"samples":(SAMPLES,5)}


def consequence(text):
    """Split a leading event clause only when its entire prefix describes the cue."""
    event = VICTORY.search(text)
    if not event or not PREFIX.fullmatch(text[:event.start()]):
        return text
    return AFTER.sub("",text[event.end():]) or text


def veto(text, identities):
    """One-way vetoes only. Matching a word here never grants motion."""
    if (not text.strip() or len(text)>512 or NOT_REQUESTED.search(text) or UNREPRESENTED.search(text)
            or MAINTENANCE.search(text) or CONFLICT.search(text)
            or (CONDITIONAL.search(text) and not VICTORY.search(text))):
        return "unsupported_or_prohibited"
    kinds = set(mentioned_kinds(text))
    if len(kinds)>1 or not kinds.issubset({i.label for i in identities}):
        return "multiple_or_absent"
    return None


def reference_unclear(text):
    return (NON_SPECIFIC.search(text) and not SPATIAL.search(text) and
            not mentioned_kinds(text) and not re.search(r"[红黄蓝绿棕橙紫黑白]|[A-Z]\d",text))


def explicit_cycles(text):
    """Retain a literal count from the oscillation clause. Never infer an action from it."""
    verb = SHAKE.search(text)
    if not verb:
        return None
    counts = COUNTS.findall(text[verb.end():])
    if not counts:
        return None
    if len(counts)!=1:
        return -1
    number = counts[0].replace("两","二")
    if number.isdecimal() and len(number)<4:
        return int(number)
    if len(number)==1 and number in "零一二三四五六七八九十":
        return "零一二三四五六七八九十".index(number)
    return -1


def verify(text, decision, item):
    """Check stated quantities independently of Qwen's selected semantic values."""
    kinds = set(mentioned_kinds(text))
    if kinds and item.label not in kinds:
        return "物体类别不匹配"
    if decision.task!="above" and POSITIONING.search(text):
        return "移动夹爪对准和拿起物品存在冲突，请确认是否需要接触"
    if bool(VICTORY.search(text)) != (decision.trigger=="victory"):
        return "触发条件不匹配"
    if bool(SHAKE.search(text)) != bool(decision.cycles):
        return "需要确认是否晃动"
    if decision.cycles:
        count = explicit_cycles(text)
        if count is not None and count != decision.cycles:
            return "晃动次数不匹配"
        axes = [v for k,v in DIRECTIONS.items() if k in text]
        if axes and axes != [decision.axis]:
            return "晃动方向不匹配"
        if not axes and decision.axis!="auto" and not re.search(r"[xyz]轴|垂直|水平|竖直",text,re.I):
            return "没有足够依据选择这个晃动方向"
    return None
