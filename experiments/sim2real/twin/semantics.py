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
            "final":(FINAL,5)}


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
