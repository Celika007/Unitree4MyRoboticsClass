"""Replay the original Z1 tests for one encoder/head pair without overwriting the original logs."""
import argparse
from pathlib import Path

import check_semantic_paths
import check_scene_language
import replay_recorded
from model_lifecycle import model_slot
from task_policy import TaskPolicy


def check(size):
    output = Path(__file__).parent/"logs"/("regression-190405-"+size)
    output.mkdir(parents=True, exist_ok=True)
    policy = TaskPolicy(model_size=size)
    failed = []
    for suite in (check_semantic_paths, check_scene_language, replay_recorded):
        policy.crop_cache.clear()
        policy.history.clear()
        try:
            suite.main(policy, output)
        except SystemExit as exc:
            if exc.code:
                failed.append(suite.__name__)
    if failed:
        raise SystemExit("Regression in " + ", ".join(failed))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model",default="2b",choices=("2b","4b"))
    args = parser.parse_args()
    with model_slot():
        check(args.model)
