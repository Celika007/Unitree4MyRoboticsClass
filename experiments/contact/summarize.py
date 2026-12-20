"""Summarize paired contact trials, checking uniqueness and expected group sizes."""
from collections import defaultdict
import csv
import json
from pathlib import Path
from statistics import mean

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent


def rows(name):
    with (HERE / (name+"_trials.csv")).open() as f:
        return list(csv.DictReader(f))


def groups(name, key="policy", task=None):
    grouped = defaultdict(list)
    for row in rows(name):
        if task is None or row["task"]==task:
            grouped[row[key]].append(row)
    for group in grouped.values():
        assert len(group)==len({r["seed"] for r in group})==10, (name,key,task)
    return grouped


def count(group, key="success"):
    return sum(int(r[key]) for r in group)


def coverage_cell(group):
    return f"{count(group)}/10 · {mean(float(r['coverage']) for r in group):.1%}"


def main():
    grab = [groups("rgb",task="static_pick"),groups("rgb",task="moving_pick"),
            groups("fast"),groups("reverse")]
    policies = [("slow","2 Hz 红块"),("feedback","50 Hz 红块"),("carrier_fusion","50 Hz 红块＋载台标记")]
    report = ["# Z1 接触实验结果","","旧推动表使用历史覆盖率计算。修正后的配对回放、官方夹爪对照与无标记结果见 [Z1 任务验收](Z1_AUDIT.md)。","","## RGB 抓放","","每格为达到抓放验收标准的回合数。常规场景用种子 100–109，快速与反向场景用 200–209。","",
              "| 方法 | 静止 | 匀速 35 mm/s | 匀速 60 mm/s | 中途反向 |","|---|---:|---:|---:|---:|"]
    for policy,label in policies:
        report.append(f"| {label} | "+" | ".join(f"{count(g[policy])}/10" for g in grab)+" |")

    verify = rows("confirmation")
    movers = [r for r in verify if r["task"]=="moving_pick"]
    pushers = [r for r in verify if r["task"]=="push_t"]
    assert len(movers)==len(pushers)==10
    delayed = count(groups("delayed")["carrier_fusion"])
    advanced = count(groups("extrapolated")["carrier_fusion"])
    report += ["",f"独立种子 200–209 匀速抓放，载台辅助法成功 {count(movers)}/10。同一组中，观测延迟 300 ms 时成功 {delayed}/10，按估计速度外推后成功 {advanced}/10。",
               "","## Push-T","","每格为成功数与平均最终覆盖率。每组十次，成功阈值为 80%。",
               "","| 方法 | 真值 | 斜视 RGB | 增大转角和横移（真值） |","|---|---:|---:|---:|"]
    pushes = [groups(n,task="push_t") for n in ("state","rgb","rotation")]
    planners = [("open","固定直推"),("feedback","误差反馈"),("shooting_mpc","射击法 MPC"),
                ("mppi","MPPI"),("recontact_mpc","射击法＋换边")]
    for policy,label in planners:
        report.append(f"| {label} | "+" | ".join(coverage_cell(g[policy]) for g in pushes)+" |")
    report += ["",f"RGB MPPI 在独立种子 200–209 上成功 {count(pushers)}/10，平均覆盖率 {mean(float(r['coverage']) for r in pushers):.1%}。换边方法允许额外 3.2 s 和至多两次新接触，比较时应保留这一预算差异。",
               "","## 推动中的摩擦变化","",
               "| 规划器摩擦参数 | 成功数 | 平均覆盖率 |","|---|---:|---:|"]
    for key,g in groups("friction","mode").items():
        label = {"adaptive":"在线辨识","fixed":"固定为 0.60","oracle":"使用真实系数"}[key]
        report.append(f"| {label} | {count(g)}/10 | {mean(float(r['coverage']) for r in g):.1%} |")
    adaptive = groups("friction","mode")["adaptive"]
    recovered = sum(r["true_mu"]==r["final_mu"] for r in adaptive)
    report += ["",f"在线辨识最终在 {recovered}/10 个回合选中真实系数。配对数据没有显示成功率提升。","",
               "## 语言调度与 ROS 2",""]
    instructions = rows("instruction")
    correct = sum(r["expected_skill"]==r["selected_skill"] for r in instructions)
    report += [f"{len(instructions)} 个场景／留出指令组合中，技能选择正确 {correct} 次。混合场景的物理执行结果如下。两条指令在每个种子下使用相同的起始布局。",
               "","| 指令目标 | 正确选择 | 完成物理任务 | 非目标物最大平面位移 |","|---|---:|---:|---:|"]
    for label,g in groups("mixed","expected").items():
        report.append(f"| {label} | {sum(r['selected']==label for r in g)}/10 | {count(g,'task_success')}/10 | {1000*max(float(r['other_peak_xy_m']) for r in g):.2f} mm |")
    report += ["","ROS 2 使用持续运行的物理仿真和桥接器回传的物体位姿。以下均为实际运行，包含未达到 80% 阈值的回合。",
               "","| 种子 | 控制器 | 命令条数 | 最终覆盖率 |","|---:|---|---:|---:|"]
    for r in json.loads((HERE/"ros_trials.json").read_text()):
        report.append(f"| {r['seed']} | {r['policy']} | {r['commands']} | {r['coverage']:.1%} |")
    report += ["","## 复核","","原始 CSV 每行一个回合。相机漏检计数对应各控制器自己的采样频率；跨频率比较时应除以各自的采样帧数。规划耗时受 CPU 并发影响。每格十次只能作为阶段性证据。",
               "","![抓放成功数与推动覆盖率逐回合分布](comparison.png)",""]
    (HERE/"RESULTS.md").write_text("\n".join(report))

    fig, axes = plt.subplots(1,2,figsize=(11,4.15),layout="constrained")
    colors = ["#7396ac","#176f82","#dc832e"]
    x=np.arange(4)
    for i,((policy,_),label) in enumerate(zip(policies,["2 Hz","50 Hz","50 Hz + carrier"])):
        axes[0].bar(x+(i-1)*.25,[count(g[policy]) for g in grab],.24,label=label,color=colors[i])
    axes[0].set(xticks=x,xticklabels=["Static","35 mm/s","60 mm/s","Reversal"],
                ylabel="Successful placements / 10", title="RGB pick and place",ylim=(0,12))
    axes[0].legend(fontsize=8,loc="upper center",ncol=3,frameon=False)
    for i,(policy,_) in enumerate(planners):
        vals=[float(r["coverage"]) for r in pushes[1][policy]]
        axes[1].scatter(i+np.linspace(-.12,.12,len(vals)),vals,s=20,color=colors[1],alpha=.8)
        axes[1].hlines(mean(vals),i-.2,i+.2,color="black",lw=2)
    axes[1].axhline(.8,ls="--",lw=1,color=colors[2],label="Success threshold")
    axes[1].set(xticks=np.arange(5),xticklabels=["Straight","Feedback","Shooting","MPPI","Recontact"],
                ylabel="Final target coverage",ylim=(0,1.06),title="RGB Push-T (10 paired seeds)")
    axes[1].legend(fontsize=8,frameon=False)
    for ax in axes:
        ax.spines[["top","right"]].set_visible(False)
    fig.savefig(HERE/"comparison.png",dpi=160)
    plt.close(fig)


if __name__=="__main__":
    main()
