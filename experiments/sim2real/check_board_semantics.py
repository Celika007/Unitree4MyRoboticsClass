"""Use Qwen on an actual saved observation and crop. This script opens no device."""
import argparse
import json
from pathlib import Path

import cv2
import torch

from task_policy import TaskPolicy


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("session",type=Path)
    args = parser.parse_args()
    path = args.session
    frame = json.loads((path/"observed.json").read_text())
    image = cv2.cvtColor(cv2.imread(str(path/"observed.png")),cv2.COLOR_BGR2RGB)
    policy = TaskPolicy()
    policy.observe_instances(image,frame)
    question = "请列出蓝色操作板上各物品的类别和实例编号，不要执行动作。"
    answer, _, _ = policy.ask_task(image,question,{"scene_estimate":frame,"calibrated_camera":False})
    result = {"frame_index":frame["frame_index"],"objects":frame["objects"],
              "question":question,"scene_answer":answer,
              "all_ids_mentioned":all(obj["id"] in answer["reply"] for obj in frame["objects"]),
              "motor_commands_sent":False,
              "gpu_peak_mib":round(torch.cuda.max_memory_allocated()/1024**2)}
    (path/"qwen.json").write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding="utf-8")
    print(json.dumps(result,ensure_ascii=False))
    if answer["plan"] is not None:
        raise SystemExit("Observation-only question returned an action")


if __name__ == "__main__":
    main()
