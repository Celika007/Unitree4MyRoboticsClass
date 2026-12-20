"""Offline MuJoCo kinematics + synthetic encoder-plant regression. Never opens UDP.

This is not an identified Z1 dynamics model or a hardware accuracy certificate.
The bias cases reproduce offsets found in chat-20261216-100451.jsonl.
"""
import argparse
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np

from link import JOINTCTRL, Link
from scene import build
from skill_runtime import SkillSession

HERE = Path(__file__).parent


def rollout(model, initial, plan, *, controller="action-head", biased=False, frozen=False, embedding=None):
    clock = [100.]
    q = np.array(initial, dtype=float)
    # Corresponds to observed steady J2/J3 offsets; gripper open offset ~0.48deg.
    bias = np.deg2rad([0, -.33, .55, 0, 0, 0, .48]) if biased else np.zeros(7)
    trace = []
    with patch("time.monotonic", side_effect=lambda: clock[0]):
        link = Link(model.actuator_ctrlrange.copy(), demo=True)
        assert link.port is None
        link.update(q, JOINTCTRL, clock[0])
        link.snapshot()
        session = SkillSession(link, model, controller=controller)
        embedding = np.r_[0, 0, 0, 1, 0, 0, np.zeros(128)] if embedding is None else np.asarray(embedding)
        report = session.propose_plan(plan, embedding, None, q, clock[0], 0., "执行测试任务")
        session.apply(0.)
        start = session.kin.pose(q)[0]
        for step in range(25000):
            clock[0] += .004
            link.snapshot()
            link.update(q, JOINTCTRL, clock[0])
            if link.reference is not None and not frozen:
                effective_bias = bias.copy()
                if plan["skill"] == "gripper":
                    effective_bias[:6] = 0.
                else:
                    effective_bias[6] = 0.
                q += .15*(link.reference+effective_bias-q)
            result = session.poll(0.)
            if step % 50 == 0:
                trace.append({"seconds": round(clock[0]-100, 4), "q_deg": np.rad2deg(q).tolist(),
                              "tcp_m": session.kin.pose(q)[0].tolist()})
            if result is not None:
                break
        success = "确认技能完成" in session.last_result
        return {"plan": plan, "controller": controller, "biased": biased, "frozen": frozen,
                "passed": not success if frozen else success,
                "result": session.last_result, "elapsed_s": round(clock[0]-100, 4),
                "preflight": report, "final_deg": np.rad2deg(q).tolist(),
                "tcp_delta_mm": ((session.kin.pose(q)[0]-start)*1000).tolist(),
                "metrics": session.last_metrics, "trace": trace}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=HERE / "logs/regression-20261216.json")
    parser.add_argument("--language-results", type=Path, help="also replay actual Qwen plans and embeddings")
    args = parser.parse_args()
    model = build()
    probe = json.loads((HERE / "logs/probe-20261216.json").read_text())
    initial = np.deg2rad(probe["measured_deg"])
    rows = []
    for controller in ("servo", "action-head"):
        for biased in (False, True):
            rows.append(rollout(model, initial, {"skill":"move", "delta_cm":[0,0,5]},
                                controller=controller, biased=biased))
        rows.append(rollout(model, initial, {"skill":"path", "steps_cm":[[0,0,5],[0,0,-5]]},
                            controller=controller, biased=True))
    q = initial.copy()
    q[6] = np.deg2rad(-30.)
    for plan in ({"skill":"gripper","delta_opening_deg":25},
                 {"skill":"gripper","opening_deg":25}, {"skill":"gripper","action":"close"}):
        rows.append(rollout(model, q, plan, biased=True))
    rows.append(rollout(model, initial, {"skill":"move","delta_cm":[0,0,5]}, frozen=True))
    if args.language_results:
        for row in json.loads(args.language_results.read_text())["cases"]:
            if row.get("passed") and row.get("embedding") is not None:
                result = rollout(model, initial, row["answer"]["plan"], biased=True, embedding=row["embedding"])
                result["qwen_question"] = row["question"]
                result["embedding_source"] = str(args.language_results)
                rows.append(result)
    for row in rows:
        print(json.dumps({k:v for k,v in row.items() if k not in ("trace","preflight")}, ensure_ascii=False), flush=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps({"motor_commands_sent":False,
        "scope":"MuJoCo FK/IK, synthetic first-order encoder plant, not physical Z1 validation", "cases":rows},
        ensure_ascii=False, indent=2), encoding="utf-8")
    if not all(row["passed"] for row in rows):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
