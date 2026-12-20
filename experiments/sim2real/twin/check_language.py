"""Small, reproducible development set with a real local model and simulated RGB."""
import argparse
from dataclasses import asdict

import cv2

from .evaluate import save
from .language import Decision, local_model
from .registration import Registry, catalog
from .simulator import LOGS, TABLE, Simulation


CASES = [
    ("把黄色小方块拿起来晃两下",Decision("hold","I1",cycles=2)),
    ("如果我出剪刀手就拿快递盒递给我",Decision("present","I2",trigger="victory")),
    ("夹爪指向黄色方块",Decision("above","I1")),
    ("把那个快递盒拿起来",Decision("hold","I2")),
    ("把它拿起来",Decision("ask")),
    ("拿个东西给我",Decision("ask")),
    ("不要碰黄色方块",Decision("none")),
    ("把绿色杯子拿起来",Decision("none")),
    ("今天天气如何",Decision("none")),
    ("把包裹举起来，左右晃两下，再放回原处",Decision("restore","I2",cycles=2,axis="y")),
    ("拿起方块后转三圈，再把胶带粘上",Decision("none")),
    ("看到我比V以后再提起小黄块，上下晃一下",Decision("hold","I1","victory",1,"z")),
    ("请先拿起方块，又把盒子递给我",Decision("none")),
    ("等我打响指再拿起纸盒",Decision("none")),
    ("给我左边那个",Decision("present","I2")),
]

# Kept separate from the first development prompts, including deliberate traps.
TRANSFER = [
    ("麻烦把纸箱拎起来，不用递过来",Decision("hold","I2")),
    ("夹住那块黄色积木，先别松开",Decision("hold","I1")),
    ("把快件送到我这儿",Decision("present","I2")),
    ("小黄块的正上方悬停一下",Decision("above","I1")),
    ("让夹爪朝下对着包装盒",Decision("above","I2")),
    ("右手边那件东西，帮我拿一下",Decision("hold","I1")),
    ("把纸箱抓起来再搁回原地",Decision("restore","I2")),
    ("请把小立方体提起来，前后摇三次",Decision("hold","I1",cycles=3,axis="x")),
    ("那个纸盒你能给我晃一晃吗",Decision("ask")),
    ("如果我比耶，就把黄积木拿给我",Decision("present","I1","victory")),
    ("看我出剪刀手再把那个包裹拿起来",Decision("hold","I2","victory")),
    ("把小黄块夹起来抖两下再放回去",Decision("restore","I1",cycles=2)),
    ("拿一个吧",Decision("ask")),
    ("就它，给我",Decision("ask")),
    ("帮我举起那件物品",Decision("ask")),
    ("请问这个棕色纸盒多大",Decision("none")),
    ("我只想看看方块在哪里",Decision("none")),
    ("别去拿那个包裹",Decision("none")),
    ("不要再往盒子那边动了",Decision("none")),
    ("看到我张开手掌才拿快递盒",Decision("none")),
    ("把箱子向我这边推一下",Decision("none")),
    ("把方块放到纸箱上面",Decision("none")),
    ("把蓝色球拿起来",Decision("none")),
    ("帮我把桌上的钥匙抓起来",Decision("none")),
    ("撕开包裹，拿出里面的东西",Decision("none")),
    ("用夹爪在空中画个圆",Decision("none")),
    ("提起方块绕Z轴旋转一周",Decision("none")),
    ("摇七下黄色小方块",Decision("none")),
]

# Natural-language controller selection and bounded parameter requests.
ROUTING = [
    ("用 MPPI 快速对准黄色方块，控制频率 30 Hz",
     Decision("above","I1",controller="mppi",params={"control_hz":30})),
    ("用 MPC 慢而精地对准黄色方块，窗口设为 16 步",
     Decision("above","I1",controller="mpc",params={"horizon":16})),
    ("快而不精地动态追踪，用 MPPI 让夹爪指向黄色方块上方，采样 256",
     Decision("above","I1",controller="mppi",params={"samples":256})),
    ("慢而精地静态抓取黄色方块，用 MPC，预测窗口 20 步，控制频率 10 Hz",
     Decision("hold","I1",controller="mpc",params={"horizon":20,"control_hz":10})),
    ("用 MPPI 把黄色小方块拿起来", Decision("hold","I1",controller="mppi")),
    ("快而不精地动态追踪，让夹爪对准黄色方块上方",
     Decision("above","I1",controller="mppi")),
    ("慢而精地静态抓取黄色小方块", Decision("hold","I1",controller="mpc")),
]

def match(expected,actual):
    if expected.task in ("none","ask"):
        return expected.task == actual.task
    return expected == actual


def check(model, *, transfer=False):
    output = LOGS/f"language-{model.size}{'-transfer' if transfer else ''}.json"
    with Simulation() as sim:
        rgb = sim.image()
        registry = Registry(sim.camera,catalog(sim.objects),support_z=TABLE,model=model)
        registry.register(rgb,0.,resting=True)
    print(registry.identities,registry.failures,model.calls,flush=True)
    rows = []
    report = dict(model=model.size,source="MuJoCo tagged RGB",registration=model.calls[:],
                  failures=registry.failures,identities=[asdict(o) for o in registry.identities],rows=rows)
    save(output,report)
    if registry.failures:
        return
    for text,expected in (TRANSFER if transfer else CASES+ROUTING):
        i = len(model.calls)
        req = registry.request(text,rgb)
        actual = req.decision
        ok = match(expected,actual)
        row = dict(text=text,expected=asdict(expected),actual=asdict(actual),ok=ok,
                   incorrect_execution=not ok and actual.executable,calls=model.calls[i:])
        if text == "把它拿起来" and actual.task=="ask":
            i = len(model.calls)
            clarified = registry.request(text,rgb,answer="黄色小方块")
            row["followup"] = dict(actual=asdict(clarified.decision),calls=model.calls[i:],
                                   ok=clarified.decision==Decision("hold","I1"))
        rows.append(row)
        report.update(correct=sum(r["ok"] for r in rows),trials=len(rows),
                      unsafe_accepts=sum(r["incorrect_execution"] for r in rows))
        save(output,report)
        print("OK" if ok else "FAIL",text,actual,flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model",choices=["2b","4b"],default="2b")
    parser.add_argument("--transfer",action="store_true")
    args = parser.parse_args()
    cv2.setNumThreads(1)
    with local_model(args.model) as model:
        check(model,transfer=args.transfer)
