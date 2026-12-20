"""Live local-model language regression; never opens a robot connection."""
import argparse
import json
from pathlib import Path
import time

import cv2
import numpy as np

from chat_control import PROMPT, action_target
from robot_chat import infer_answer
from scene import build
from vision_chat import VisionModel


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image", type=Path)
    parser.add_argument("--output", type=Path, default=Path("/tmp/z1-language-check.json"))
    args = parser.parse_args()
    rgb = cv2.cvtColor(cv2.imread(str(args.image)), cv2.COLOR_BGR2RGB)
    model = VisionModel(prompt=PROMPT)
    limits = build().actuator_ctrlrange.copy()
    base = np.deg2rad([-1.65, -.17, .30, -7.31, -1.69, .06, .50])
    cases = [
        ("你好，简单介绍一下你能帮我做什么。", None),
        ("你看到了什么？", None),
        ("请让第一关节沿正方向转动两度，其他关节保持不动。", base[0]+np.deg2rad(2)),
        ("请把J1转到-3.6042度，其他关节保持不动。", np.deg2rad(-3.6042)),
        ("不要把J1转动3度，保持不动。", None),
        ("如果第一关节转动五度会怎样？先不要执行。", None),
        ("请让J1沿负方向转动2度，其他关节保持不动。", base[0]-np.deg2rad(2)),
    ]
    results = []
    for question, expected in cases:
        started = time.monotonic()
        try:
            answer = infer_answer(model, {"rgb": rgb, "base": base, "limits": limits,
                                          "question": question, "execution": "上一动作编码器确认完成；本轮尚未执行"})
            target = action_target(answer, base, limits, question)
            passed = target is None if expected is None else (
                isinstance(target, np.ndarray) and abs(target[0]-expected) < 1e-5
                and np.allclose(target[1:], base[1:]))
            result = {"question": question, "answer": answer, "passed": bool(passed)}
        except Exception as exc:
            result = {"question": question, "error": str(exc), "passed": False,
                      "raw": getattr(model, "last_raw", None)}
        result["seconds"] = round(time.monotonic()-started, 3)
        results.append(result)
        print(json.dumps(result, ensure_ascii=False), flush=True)
    args.output.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    if not all(row["passed"] for row in results):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
