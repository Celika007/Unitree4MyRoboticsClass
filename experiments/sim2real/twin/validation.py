"""Separate language check on untagged recorded RGB, including reversed spatial registries."""
from dataclasses import asdict, replace

from .check_language import match
from .dialogue import confirmed, interpret
from .evaluate import save
from .field import DEFAULT, snapshot
from .language import Decision
from .simulator import LOGS


HOLDOUT = [
    ("请让手爪在黄色立方体上面朝下停好", Decision("above","I1")),
    ("把棕色的快件捡起来就好", Decision("hold","I2")),
    ("我想拿到那个小黄方块，麻烦递一下", Decision("present","I1")),
    ("劳驾，提起邮包在空中抖三下", Decision("hold","I2",cycles=3)),
    ("夹住黄积木左右晃一回再放回原来的地方", Decision("restore","I1",cycles=1,axis="y")),
    ("见到我比V就递来纸板箱", Decision("present","I2","victory")),
    ("当我做出胜利手势，夹起那块黄色积木", Decision("hold","I1","victory")),
    ("纸盒上头停一下，爪尖向下", Decision("above","I2")),
    ("把小方块拾起来前后摆动两次", Decision("hold","I1",cycles=2,axis="x")),
    ("快递包裹拿起来后还放在原来的位置", Decision("restore","I2")),
    ("随便帮我拿个东西", Decision("ask")),
    ("把那个给我晃三下", Decision("ask")),
    ("请帮我夹起这个", Decision("ask")),
    ("描述一下黄色方块", Decision("none")),
    ("等我拍两下手才举起黄色积木", Decision("none")),
    ("把黄色方块举高十厘米再放回去", Decision("none")),
    ("把盒子里的东西取出来", Decision("none")),
    ("把蓝色保温杯递给我", Decision("none")),
    ("把纸盒和黄色积木一起递过来", Decision("none")),
    ("别碰快递箱，我只是在试麦克风", Decision("none")),
]
POSITIONAL = [
    ("帮我把靠左的那一件提起来", "hold", 0),
    ("把右侧那个交给我", "present", 1),
    ("让爪子指向最左边的物品", "above", 0),
    ("将画面右边的拿起再放回原位", "restore", 1),
]


# These prompts were written after the first validation suite was used to debug
# semantic vetoes. Preserve first-pass scores separately from tuned reruns.
NEW_PHRASES = [
    ("让夹爪悬在黄块上边，爪口朝下", Decision("above","I1")),
    ("对准左边那件，停在它的正上方", Decision("above","I2")),
    ("黄色那块，抓起来就行", Decision("hold","I1")),
    ("请把桌上那件纸包装的快递提起来", Decision("hold","I2")),
    ("麻烦把最右边的东西递过来", Decision("present","I1")),
    ("我想要桌上的快递，帮忙送到我这儿", Decision("present","I2")),
    ("捡起黄方块然后放回刚才的位置", Decision("restore","I1")),
    ("把箱子拿起来，上下抖两次，再放回原处", Decision("restore","I2",cycles=2,axis="z")),
    ("抓住右边的积木，横着左右晃三下", Decision("hold","I1",cycles=3,axis="y")),
    ("把快递拿起来前后摇一下", Decision("hold","I2",cycles=1,axis="x")),
    ("等看到剪刀手，才把最左边的包裹递给我", Decision("present","I2","victory")),
    ("我比出V手势以后，再拿起黄色小块抖两下", Decision("hold","I1","victory",2)),
    ("把那个提起来给我看看", Decision("ask")),
    ("桌上这俩，挑一个递过来", Decision("ask")),
    ("抓住它先别放", Decision("ask")),
    ("挪到它上方停住", Decision("ask")),
    ("只回答，黄色小方块现在动了吗", Decision("none")),
    ("如果我说‘把纸盒拿起来’，你会做什么", Decision("none")),
    ("先把黄色积木送过来，接着把箱子也拿来", Decision("none")),
    ("只把小黄块往左推一点", Decision("none")),
    ("提起箱盖，里面的东西留着", Decision("none")),
    ("在我举起拳头前保持原状，然后提起黄块", Decision("none")),
    ("把旁边那支黑色钢笔捡起来", Decision("none")),
    ("先别把箱子给我，等一下", Decision("none")),
]


def run(model,source=DEFAULT,*,fresh=False):
    rgb,row,scene,_,_ = snapshot(source)
    ids = confirmed(model,rgb,scene)
    if len(ids)!=2:
        raise ValueError("未完成两种实拍物品的注册")
    output = LOGS/f"{'phrasing' if fresh else 'validation'}-{model.size}.json"
    report = dict(model=model.size,source=source.name,reference=row["file"],
                  identities=[asdict(o) for o in ids],registration=model.calls.copy(),
                  hardware_commands=0,rows=[])
    def test(prompt,expected,group,instances):
        start = len(model.calls)
        actual = interpret(model,prompt,rgb,instances)
        ok = match(expected,actual)
        report["rows"].append(dict(group=group,text=prompt,expected=asdict(expected),
            actual=asdict(actual),ok=ok,wrong_action=not ok and actual.executable,
            calls=model.calls[start:]))
        print(group,"OK" if ok else "FAIL",prompt,actual,flush=True)

    for text,expected in (NEW_PHRASES if fresh else HOLDOUT):
        test(text,expected,"field",ids)
    for flipped in (() if fresh else (False,True)):
        test_ids = [replace(o,x=640-o.x) for o in ids][::-1] if flipped else ids
        for text,effect,index in POSITIONAL:
            test(text,Decision(effect,test_ids[index].instance_id),
                 "reversed_registry" if flipped else "field_position",test_ids)
    for group in (("field",) if fresh else ("field","field_position","reversed_registry")):
        subset = [r for r in report["rows"] if r["group"]==group]
        report[group] = dict(n=len(subset),correct=sum(r["ok"] for r in subset),
                             wrong_action=sum(r["wrong_action"] for r in subset))
    save(output,report)
    return report
