"""Independent checks on proposed effects. Never construct motion from a word match."""
import math
import re

if __package__:
    from .chat_control import number
    from .scene_planner import ALIASES, mentioned_kinds
else:
    from chat_control import number
    from scene_planner import ALIASES, mentioned_kinds


NUM = r"(半|\d+(?:\.\d+)?|[零〇一二两三四五六七八九十百]+)"
COUNT = re.compile(NUM + r"\s*(次|下|遍|回|秒)")
ITEMS = re.compile(NUM + r"\s*(?:个|只|件|块|枚)\s*(?=([^,，。；;、]{1,10}))")
LENGTH = re.compile(NUM + r"\s*(毫米|厘米|公分|mm|cm|米|m\b)", re.I)
UNIT_CM = {"mm":.1,"毫米":.1,"cm":1,"厘米":1,"公分":1,"m":100,"米":100}
SWAY = re.compile(r"晃|摇|摆动|抖|来回|往返|shake|oscillat", re.I)
AXIS = re.compile(r"([xyz])\s*轴?|上下|竖直|垂直|左右|前后", re.I)
SEPARATOR = re.compile(r"[，,。；;、]|然后|接着|之后|再")
ORIENTATION = {"上下":"z", "竖直":"z", "垂直":"z", "左右":"y", "前后":"x"}
DIMENSION = re.compile(r"(?:边长|尺寸|长宽高)\s*(?:是|为|约)?\s*" + NUM +
                       r"(?:\s*[乘×xX*]\s*" + NUM + r"\s*[乘×xX*]\s*" + NUM +
                       r")?\s*(毫米|厘米|公分|mm|cm|米|m\b)", re.I)


def value(n):
    return .5 if n == "半" else number(n)


def check_cardinality(question, objects):
    """A comparative reference still presupposes that all its instances exist."""
    for n, scope in ITEMS.findall(question):
        if value(n) <= 1:
            continue
        kinds = mentioned_kinds(scope)
        if not kinds and not re.search("物体|东西|物品|目标", scope):
            continue
        count = sum(not kinds or o["candidate"] in kinds for o in objects)
        if value(n) > count:
            raise ValueError(f"原话提到 {value(n):g} 件符合描述的物品，本帧仅复核了 {count} 件")


def check_order(phrase, calls, kinds):
    """Verify the order of unambiguous landmarks without reinterpreting reverse-time clauses."""
    if re.search("之前|以前|先于|事先|完成前|之前先",phrase):
        return
    markers = [(m.start(),key) for key,pattern in ALIASES.items()
               if (m := pattern.search(phrase))]
    markers += [(m.start(),"pause") for m in COUNT.finditer(phrase) if m[2] == "秒"]
    if len(markers) > 1:
        proposed = [kinds[c[1]] if c[0] in ("above","pick") else c[0] for c in calls]
        trace = iter(proposed)
        for _,token in sorted(markers):
            if token not in trace:
                raise ValueError("操作物体或停留时间的顺序与原话不符")
    # A single primitive cannot stand in for several ordered requests. A
    # second clause may express just a quantity for the previous step.
    if len(calls) == 1 and re.search(r"然后|接着|随后|.{2,}再(?!次|来)",phrase):
        raise ValueError("指令包含后续步骤，不能只做第一个动作")


def size_matches(question, obj):
    for match in DIMENSION.finditer(question):
        a,b,c,unit = match.groups()
        given = [value(n)*UNIT_CM[unit.lower()] for n in [a,b or a,c or a]]
        measured = sorted(v*100 for v in obj["size_m"])
        if any(abs(u-v) > .01 for u,v in zip(sorted(given),measured)):
            return False
    return True


def describe(obj, objects):
    """Compute comparative descriptions from the current measured-size registry."""
    size = obj["size_m"]
    dims = "×".join(f"{v*100:g}" for v in size)
    volume = math.prod(size)
    rest = [math.prod(o["size_m"]) for o in objects if o["id"] != obj["id"]]
    comparison = ""
    if rest and volume > max(rest):
        comparison = "，体积最大"
    elif rest and volume < min(rest):
        comparison = "，体积最小"
    shape = ("黄色方块，正方体" if obj["candidate"] == "yellow_cube"
             else "棕色纸质快递盒，长方体，有白色面单")
    return f"{shape}，尺寸{dims}厘米{comparison}。"


def signed_axis(clause):
    """Return a signed base-frame axis only when the wording determines one."""
    explicit = re.search(r"([xyz])\s*轴?",clause,re.I)
    axis = explicit[1].lower() if explicit else None
    vertical = re.search(r"升高|抬高|上升|向上|上移|往上|抬升|上抬|提高|升起",clause)
    down = re.search(r"降低|下降|向下|下移|往下|降下|下落|下压",clause)
    if (vertical or down) and axis in (None,"z"):
        if vertical and down:
            return None
        return "z", 1 if vertical else -1
    if axis:
        positive = re.search(r"正|增加|\+",clause)
        negative = re.search(r"负|反向|减少|[-−]",clause)
        if bool(positive) != bool(negative):
            return axis, 1 if positive else -1
    return None


def check_translations(question, calls):
    if re.search(r"半径|直径|圆周|绕圈|[\d一二两三四五六七八九十半]\s*(?:圈|度|°)|每秒|/s\b",question):
        raise ValueError("计划不支持圆弧、定量旋转或指定速度，不能忽略这些约束")
    moves = [c for c in calls if c[0] == "move"]
    expected = []
    for clause in SEPARATOR.split(question):
        distances = LENGTH.findall(clause)
        if not distances:
            continue
        direction = signed_axis(clause)
        if not direction:
            # Known-size descriptions don't require a move. A radius, clearance
            # or other distance is never evidence for a straight-line motion.
            continue
        if len(distances) != 1:
            raise ValueError("每段位移需独立说明方向和距离")
        n, unit = distances[0]
        expected.append((direction[0], direction[1]*value(n)*UNIT_CM[unit.lower()]))
    if len(moves) != len(expected) or any(axis != c[1] or abs(dist-c[2]) > 1e-6
                                         for c,(axis,dist) in zip(moves,expected)):
        raise ValueError("位移方向、段序或距离不符。只接受明确的基座轴正负向或上下位移")


def shake_axes(question):
    """Leave unspecified directions open. Keep each explicit direction local to its effect."""
    axes = []
    for clause in SEPARATOR.split(question):
        if not SWAY.search(clause):
            continue
        explicit = [m[1].lower() if m[1] else ORIENTATION[m[0]] for m in AXIS.finditer(clause)]
        axes.extend(explicit or [None])
    return axes


def check_counts(question, program):
    """Match ordered quantities. Checking a sum would miss swaps between different axes."""
    tree = program["tree"]
    calls = program["steps"]
    whole_repeat = tree[-1][0] == "repeat" and len(tree[-1]) == 2
    if whole_repeat:
        calls = calls[:len(calls)//tree[-1][1]]
    check_translations(question, calls)
    durations = [c[1] for c in calls if c[0] == "pause"]
    intervals = [value(n) for n,unit in COUNT.findall(question) if unit == "秒"]
    if durations != intervals:
        raise ValueError("暂停的时间或顺序与指令不一致")
    shakes = [c for c in calls if c[0] == "shake"]
    if shakes and not SWAY.search(question):
        raise ValueError("不能用晃动替代未支持的动作")
    totals = [value(n) for n,unit in COUNT.findall(question) if unit != "秒"]
    if whole_repeat:
        if not totals or totals.pop() != tree[-1][1]:
            raise ValueError("整组重复次数与指令不一致")
    if not shakes:
        if totals and (len(totals) != 1 or sum(c[0] == "pick" for c in calls) != totals[0]):
            raise ValueError("重复次数不一致")
        if totals and totals[0] > 1 and any(c[0] == "place" for c in calls):
            n = int(totals[0])
            if len(calls)%n or calls[:len(calls)//n]*n != calls:
                raise ValueError("每一遍必须完成相同的全部步骤")
        return
    axes = shake_axes(question)
    if (len(axes) != len(shakes) or any(a and a != c[1] for a,c in zip(axes,shakes))
            or (totals or [1]) != [c[2] for c in shakes]):
        raise ValueError("晃动轴、顺序或往返次数与要求不符。上下是 z，左右是 y，前后是 x，未指定则方向不限")
