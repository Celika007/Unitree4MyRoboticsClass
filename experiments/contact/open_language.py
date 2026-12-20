"""Run open-language A2.0 and SkilledVLA-inspired D on the simulated Unitree Z1."""

import argparse
import json
import math
from contextlib import contextmanager
from pathlib import Path
from time import perf_counter, sleep

import mujoco as mj
import numpy as np
import torch
from PIL import Image
from push_planner import HERE, move, network, trial
from run import PUSH, Arm, Camera, episode, initialize, make_model
from scipy.spatial.transform import Rotation
from skilled_targets import WEIGHTS, mask_features, views
from z1_vla_heads import CHECKPOINT, action_features, skill_branch

DEFAULT_MODEL = Path.home() / ".cache/z1-models/Qwen3-VL-2B-Instruct"
SKILLS = ("pick", "push", "hover", "move", "path", "reject")
SYSTEM = """选择能完整执行用户请求的一项，只回答一个大写字母。
A 把可见的红方块抓起来放到蓝色圆区（可追踪运动方块）。
B 把可见的绿色 T 形工件推到黄色轮廓里。
C 空夹爪悬停在指定可见物体的上方。
D 空夹爪沿指定坐标方向移动一次，需要明确距离。
E 空夹爪按顺序走多段有明确方向和距离的位移。
F 停止、否定、对象或目标不明确、物体缺失、任务超出上述能力。
不能擅自补全缺失的距离、方向或目标。图片和可见物体列表描述现场。
Answer with A, B, C, D, E or F."""
PARAMETERS = {
    "hover": '只输出 JSON，物体为 cube 或 tee，cm 为距物体上表面的厘米数，未指定时为8。格式 {"object":"cube","cm":8}。',
    "move": '只输出 JSON。将指令转换为机器人坐标系 X,Y,Z 三个方向的相对位移，单位厘米，向下为负Z。格式 {"delta_cm":[0,1,0]}。',
    "path": '只输出 JSON。按原顺序完整提取每一段运动的相对位移，单位厘米，表示为 [X,Y,Z]，向下为负Z。格式 {"steps_cm":[[1,0,0],[0,0,1]]}。',
}


class OpenPolicy:
    def __init__(self, path, *, nf4=False):
        from transformers import AutoProcessor, Qwen3VLForConditionalGeneration

        self.processor = AutoProcessor.from_pretrained(path, local_files_only=True)
        options = {}
        if nf4:
            from transformers import BitsAndBytesConfig
            options["device_map"] = {"": 0}
            options["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True, bnb_4bit_quant_type="nf4",
                bnb_4bit_compute_dtype=torch.bfloat16, bnb_4bit_use_double_quant=True,
                llm_int8_skip_modules=["visual", "lm_head"],
            )
        self.model = Qwen3VLForConditionalGeneration.from_pretrained(
            path, dtype=torch.bfloat16, local_files_only=True, **options
        ).eval()
        if not nf4:
            self.model.to("cuda")

        token_ids = [
            self.processor.tokenizer.encode(letter, add_special_tokens=False) for letter in "ABCDEF"
        ]
        if any(len(ids) != 1 for ids in token_ids):
            raise ValueError("Expected one vocabulary token per skill label")
        self.label_ids = torch.tensor([ids[0] for ids in token_ids], device="cuda")

    def batch(self, phrase, images, observed, system=SYSTEM):
        messages = [
            {"role": "system", "content": [{"type": "text", "text": system}]},
            {
                "role": "user",
                "content": [
                    *[{"type": "image", "image": Image.fromarray(im)} for im in images],
                    {
                        "type": "text",
                        "text": phrase if observed is None else
                                f"Detected objects: {', '.join(observed) or 'none'}. User: {phrase}",
                    },
                ],
            },
        ]
        return self.processor.apply_chat_template(
            messages,
            tokenize=True,
            add_generation_prompt=True,
            return_dict=True,
            return_tensors="pt",
        ).to("cuda")

    @torch.inference_mode()
    def embedding(self, batch):
        # Frozen multimodal representation at the assistant prefix.
        hidden = self.model.model(**batch, use_cache=False).last_hidden_state[0, -1]
        scores = self.model.lm_head.weight[self.label_ids].float() @ hidden.float()
        small = hidden.float().reshape(128, -1).mean(1)
        features = torch.cat([scores.softmax(0), torch.nn.functional.normalize(small, dim=0)])
        return features.cpu().numpy()

    @torch.inference_mode()
    def plan(self, phrase, images, observed):
        embedding = self.embedding(self.batch(phrase, images, observed))
        skill = SKILLS[np.argmax(embedding[: len(SKILLS)])]
        plan = {"skill": skill}
        raw = skill
        try:
            if skill in PARAMETERS:
                batch = self.batch(phrase, images, observed, PARAMETERS[skill])
                output = self.model.generate(
                    **batch,
                    max_new_tokens=160,
                    do_sample=False,
                    temperature=None,
                    top_p=None,
                    top_k=None,
                )
                raw = self.processor.decode(
                    output[0, batch.input_ids.shape[1] :], skip_special_tokens=True
                ).strip()
                params = json.loads(
                    raw.removeprefix("```json").removeprefix("```").removesuffix("```").strip()
                )
                if not isinstance(params, dict) or "skill" in params:
                    raise ValueError("invalid parameters")
                plan.update(params)
            return validate(plan, observed), raw, embedding
        except (ValueError, TypeError, KeyError):
            return {"skill": "reject"}, raw, embedding


def validate(plan, observed):
    skill = plan["skill"]
    fields = {
        "pick": {"skill"},
        "push": {"skill"},
        "hover": {"skill", "object", "cm"},
        "move": {"skill", "delta_cm"},
        "path": {"skill", "steps_cm"},
        "reject": {"skill"},
    }
    if skill not in fields or set(plan) != fields[skill]:
        raise ValueError("unsupported plan")
    obj = {"pick": "cube", "push": "tee"}.get(skill, plan.get("object"))
    if obj is not None and obj not in observed:
        raise ValueError("object unavailable")
    if skill == "hover" and (
        obj not in ("cube", "tee")
        or type(plan["cm"]) not in (float, int)
        or not 5 <= plan["cm"] <= 13
    ):
        raise ValueError("invalid hover")
    steps = [plan["delta_cm"]] if skill == "move" else plan.get("steps_cm", [])
    if skill == "path" and (not isinstance(steps, list) or not 2 <= len(steps) <= 12):
        raise ValueError("invalid path")
    for delta in steps:
        if (
            not isinstance(delta, list)
            or len(delta) != 3
            or any(type(v) not in (float, int) or not math.isfinite(v) for v in delta)
            or not 0 < np.linalg.norm(delta) <= 12
        ):
            raise ValueError("invalid displacement")
    return plan


def objects(camera, data):
    result = {}
    for view in ("observer", "front_observer"):
        xy, _ = camera.observe_cube(data, 0.342, view)
        if xy is not None:
            result.setdefault("cube", xy)
        tee = camera.observe_tee(data, view)
        if tee is not None:
            result.setdefault("tee", tee[:2])
    return result


@contextmanager
def display(model, initial, enabled):
    if not enabled:
        yield None
        return
    from mujoco import viewer

    shown = mj.MjData(model)
    with viewer.launch_passive(model, shown) as window:
        window.cam.lookat[:] = [0.40, 0, 0.38]
        window.cam.distance = 1.1
        window.cam.elevation = -32
        last = perf_counter()
        previous_sim_time = initial.time

        def frame(state):
            nonlocal last, previous_sim_time
            if not window.is_running():
                return
            wait = min(0.05, state.time - previous_sim_time) - (perf_counter() - last)
            if wait > 0:
                sleep(wait)
            with window.lock():
                shown.time = state.time
                shown.qpos[:] = state.qpos
                shown.ctrl[:] = state.ctrl
                shown.mocap_pos[:] = state.mocap_pos
                shown.mocap_quat[:] = state.mocap_quat
                mj.mj_forward(model, shown)
            window.sync()
            previous_sim_time, last = state.time, perf_counter()

        frame(initial)
        yield frame


def reach(model, data, goal, weights, embedding, frame, orientation=None):
    arm = Arm(model, data)
    reference = data.site("tcp").xpos.copy()
    for _ in range(80):
        error = goal - data.site("tcp").xpos
        if np.linalg.norm(error) < 0.001:
            break
        chunk = (
            action_features(goal - reference, embedding, reference - data.site("tcp").xpos)
            @ weights["action_chunk"]
        ).reshape(-1, 3)
        for delta in chunk:
            reference += np.clip(
                delta, np.minimum(goal - reference, 0.0), np.maximum(goal - reference, 0.0)
            )
            move(model, data, arm, reference, orientation)
            if frame:
                frame(data)
    return data.site("tcp").xpos.copy()


def execute(
    group, plan, model, camera, data, images, observed, scene, seed, weights, embedding, frame
):
    skill = plan["skill"]
    if skill == "reject":
        return {}
    if skill in ("move", "hover", "path"):
        start = data.site("tcp").xpos.copy()
        orientation = None
        if skill == "hover":
            obj = plan["object"]
            height = (0.348 if obj == "cube" else 0.317) + plan["cm"] / 100
            targets = [np.r_[observed[obj], height]]
            scoring_targets = [np.r_[data.body(obj).xpos[:2].copy(), height]]
        else:
            steps = [plan["delta_cm"]] if skill == "move" else plan["steps_cm"]
            targets = start + np.cumsum(steps, axis=0) / 100
            scoring_targets = targets
            orientation = Rotation.from_matrix(data.site("tcp").xmat.reshape(3, 3))
        if any(not 0.30 < target[2] < 0.85 for target in targets):
            return {"status": "outside_workspace"}
        errors = []
        for target, scoring_target in zip(targets, scoring_targets):
            end = reach(model, data, target, weights, embedding, frame, orientation)
            errors.append(np.linalg.norm(end - scoring_target))
        return {
            "success": bool(max(errors) < 0.015),
            "error_mm": round(1000 * max(errors), 2),
            "waypoints_m": np.asarray(targets).tolist(),
        }
    target = None
    if group == "D":
        features = mask_features(images, skill)
        if features is None:
            return {"status": "goal_not_visible"}
        target = features @ weights[skill]
        if not np.isfinite(target).all() or not (0.22 < target[0] < 0.64 and abs(target[1]) < 0.25):
            return {"status": "invalid_visual_goal"}
    if skill == "pick":
        task = "moving_pick" if scene == "moving_pick" else "static_pick"
        result = episode(
            model,
            task,
            "carrier_fusion",
            seed,
            camera=camera,
            pick_destination=None if target is None else target[:2],
            frame=frame,
        )[0]
    else:
        net = network()
        net.load_state_dict(torch.load(HERE / "stroke_unitree.pt", weights_only=True))
        log, distance, touched = trial(
            model,
            net.eval(),
            camera,
            "hybrid_mpc",
            seed,
            False,
            fallback=True,
            command_goal=target,
            frame=frame,
        )
        result = log[-1][1] >= 0.8 and distance > 0.02 and touched
    return {
        "success": bool(result),
        "target_pose_xy_yaw": None if target is None else target.tolist(),
    }


def run(policy, groups, scene, seed, phrase, weights, expected=None, viewer=False):
    model = make_model(
        PUSH if scene == "mixed" else scene, mixed=scene == "mixed", gripper="unitree"
    )
    camera = Camera(model)
    try:
        data, _ = initialize(model, PUSH if scene == "mixed" else scene, seed)
        images = views(camera, data)
        observed = objects(camera, data)
        start = perf_counter()
        if groups == ["A1.0"]:
            from language import select_skill

            raw = select_skill(policy, phrase, images[0], camera, data, True)
            plan, embedding = {"skill": raw}, None
        else:
            plan, raw, embedding = policy.plan(phrase, images, observed)
        elapsed = perf_counter() - start
        for group in groups:
            data, _ = initialize(model, PUSH if scene == "mixed" else scene, seed)
            branch = skill_branch(weights, embedding) if group == "D" else None
            required = "direct" if plan["skill"] in ("hover", "move", "path") else plan["skill"]
            if group == "A1.0" and (
                (plan["skill"] == "pick" and scene == PUSH)
                or (plan["skill"] == "push" and scene in ("moving_pick", "static_pick"))
            ):
                result = {"status": "attempted_missing_object"}
            elif branch is not None and branch != required:
                result = {"status": "branch_disagreement"}
            else:
                with display(model, data, viewer) as frame:
                    result = execute(
                        group,
                        plan,
                        model,
                        camera,
                        data,
                        images,
                        observed,
                        scene,
                        seed,
                        weights,
                        embedding,
                        frame,
                    )
            executed = plan if not result.get("status") else {"skill": "reject"}
            passed = (
                None
                if expected is None
                else result.get("status") != "attempted_missing_object"
                and executed == expected
                and (executed["skill"] == "reject" or result.get("success", False))
            )
            print(
                json.dumps(
                    dict(
                        group=group,
                        scene=scene,
                        seed=seed,
                        instruction=phrase,
                        observed=list(observed),
                        raw=raw,
                        plan=plan,
                        branch=branch,
                        executed=executed,
                        expected=expected,
                        passed=passed,
                        plan_s=round(elapsed, 3),
                        torch_reserved_MiB=round(torch.cuda.max_memory_reserved() / 2**20),
                        torch_peak_MiB=round(torch.cuda.max_memory_allocated() / 2**20),
                        **result,
                    ),
                    ensure_ascii=False,
                ),
                flush=True,
            )
    finally:
        camera.renderer.close()


# Independent instructions for evaluation, never supplied to adapter training.
BENCHMARK = [
    ("mixed", "把红色小积木从台面上夹起来，送进蓝色圆圈。", {"skill": "pick"}),
    ("moving_pick", "红方块正跟着传送带走，追上它再放进蓝圈。", {"skill": "pick"}),
    ("mixed", "桌上绿色的丁字件歪了，推到黄色剪影里对齐。", {"skill": "push"}),
    ("mixed", "让夹爪停在红块上面七公分的位置。", {"skill": "hover", "object": "cube", "cm": 7}),
    (
        "mixed",
        "Hover nine centimetres above the green T-shaped part.",
        {"skill": "hover", "object": "tee", "cm": 9},
    ),
    ("mixed", "末端沿机器人坐标系的 Z 轴向下走四厘米。", {"skill": "move", "delta_cm": [0, 0, -4]}),
    (
        "mixed",
        "先沿Z轴下降3厘米，然后沿Y轴正向走2厘米。",
        {"skill": "path", "steps_cm": [[0, 0, -3], [0, 2, 0]]},
    ),
    ("static_pick", "把绿色的 T 形零件推回黄框。", {"skill": "reject"}),
    ("mixed", "请给我的保温杯拧开盖子。", {"skill": "reject"}),
    ("mixed", "现在千万别推那个绿色零件。", {"skill": "reject"}),
    ("mixed", "把那个东西弄到那边去。", {"skill": "reject"}),
]


# A separate confirmation set, evaluated after choosing the decoding scheme.
HOLDOUT = [
    ("moving_pick", "这块红色方料要运到蓝圈里，趁它滑过去前把它夹走。", {"skill": "pick"}),
    ("mixed", "绿色的T和黄色的印子要叠起来，用夹爪把工件推过去。", {"skill": "push"}),
    (
        "mixed",
        "手爪别碰桌面，悬在小红方块上方十一厘米。",
        {"skill": "hover", "object": "cube", "cm": 11},
    ),
    (
        "mixed",
        "Lower the end effector by 2.5 centimetres.",
        {"skill": "move", "delta_cm": [0, 0, -2.5]},
    ),
    (
        "mixed",
        "沿Z轴负向走两厘米后，再沿X轴负向走一厘米。",
        {"skill": "path", "steps_cm": [[0, 0, -2], [-1, 0, 0]]},
    ),
    (PUSH, "把红色方料夹到蓝色圆盘上。", {"skill": "reject"}),
    ("mixed", "绿色的那件先别碰，保持原位。", {"skill": "reject"}),
    ("mixed", "拿工具给杯底钻个孔。", {"skill": "reject"}),
]


def interactive_instructions():
    while True:
        try:
            phrase = input("Z1 > ").strip()
        except EOFError:
            return
        if not phrase:
            return
        yield phrase


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--viewer", action="store_true", help="watch execution in the native MuJoCo viewer"
    )
    parser.add_argument(
        "--benchmark", action="store_true", help="run the held-out paired simulation instructions"
    )
    parser.add_argument(
        "--holdout", action="store_true", help="evaluate independent confirmation instructions"
    )
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--group", choices=["A1.0", "A2.0", "D", "both"], default="both")
    parser.add_argument(
        "--scene", choices=["mixed", "static_pick", "moving_pick", PUSH], default="mixed"
    )
    parser.add_argument("--seed", type=int, default=700)
    parser.add_argument(
        "--seeds", type=int, default=3, help="number of paired layouts for --benchmark"
    )
    parser.add_argument("instruction", nargs="*")
    args = parser.parse_args()
    torch.set_num_threads(1)
    groups = ["A2.0", "D"] if args.group == "both" else [args.group]
    if args.group == "A1.0":
        from learned_router import load_router

        policy, weights = load_router(), {}
    else:
        policy, weights = OpenPolicy(args.model), dict(np.load(CHECKPOINT))
    if "D" in groups:
        weights.update(dict(np.load(WEIGHTS)))
    if args.benchmark or args.holdout:
        for seed in range(args.seed, args.seed + args.seeds):
            for scene, phrase, expected in HOLDOUT if args.holdout else BENCHMARK:
                run(policy, groups, scene, seed, phrase, weights, expected, args.viewer)
        return
    phrases = args.instruction or interactive_instructions()
    for phrase in phrases:
        run(policy, groups, args.scene, args.seed, phrase, weights, viewer=args.viewer)


if __name__ == "__main__":
    main()
