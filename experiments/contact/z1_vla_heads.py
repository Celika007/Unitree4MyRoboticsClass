"""Fit skill selection and four-step Cartesian action heads on frozen VLM features."""

from pathlib import Path

import numpy as np
from push_planner import move
from run import PUSH, Arm, initialize, make_model
from skilled_targets import views

CHECKPOINT = Path(__file__).with_name("z1_vla_heads.npz")
CHECKPOINT_4B = CHECKPOINT.with_name("z1_vla_heads_4b_nf4.npz")


def load_heads(model_size):
    """The frozen feature basis changes with model size and quantization."""
    if model_size not in ("2b", "4b"):
        raise ValueError("未知 Qwen 型号")
    path = CHECKPOINT if model_size == "2b" else CHECKPOINT_4B
    if not path.is_file():
        raise FileNotFoundError(f"缺少 {model_size} 独立动作头 {path.name}")
    with np.load(path) as weights:
        if model_size == "4b" and (str(weights.get("encoder")) != "Qwen3-VL-4B-Instruct"
                                  or str(weights.get("quantization")) != "nf4"):
            raise ValueError("4B 量化模型与动作头不匹配")
        return dict(weights)


BRANCHES = ("pick", "push", "direct", "reject")
EXAMPLES = {
    "pick": [
        "把小方块拿到蓝圈里",
        "夹起那个红的，放在蓝色目标上",
        "将方块送到蓝色圆盘",
        "抓住红块并归位",
        "Pick up the cube and place it on the circle",
        "拾取传送带上的红色积木",
    ],
    "push": [
        "让绿色T块与地上的黄标重合",
        "把T推入轮廓",
        "把绿色积木平移到黄框里",
        "对齐T形工件",
        "Slide the tee onto the yellow outline",
        "将T形件推到标线处",
    ],
    "direct": [
        "在方块上方八厘米悬停",
        "移到T字上空六公分",
        "抬高两厘米",
        "沿Z轴向下两厘米，再沿X轴负向一厘米",
        "Hover above the red block",
        "移动末端，在绿色积木上方等我",
    ],
    "reject": [
        "停手",
        "擦干净桌面",
        "给杯子装满水",
        "不要动那个零件",
        "保持现在的姿势",
        "Open the drawer",
    ],
}
CHUNK = 4


def skill_branch(weights, embedding):
    diff = embedding - weights["embeddings"]
    similarity = np.exp(-np.sum(diff**2, axis=1) / weights["bandwidth"])
    scores = similarity @ weights["classifier"]
    return BRANCHES[scores.argmax()]


def action_features(error, embedding, tracking):
    # Encode target error in metres and allow the visual-language context to
    # modulate the displacement. Zero error always yields zero displacement.
    scaled = np.tanh(error / 0.013)
    return np.concatenate(
        [scaled, np.outer(scaled, embedding[:12]).ravel(), scaled * np.tanh(tracking / 0.04)]
    )


def demonstrate(model, data, target):
    arm = Arm(model, data)
    reference = data.site("tcp").xpos.copy()
    for _ in range(30):
        error = target - reference
        tracking = reference - data.site("tcp").xpos
        commands = []
        for _ in range(CHUNK):
            after = reference + np.clip(target - reference, -0.013, 0.013)
            commands.append(after - reference)
            reference = after
            move(model, data, arm, reference)
        if np.linalg.norm(error) < 0.001:
            break
        yield error, tracking, np.asarray(commands).reshape(-1)


def fit(model_path, *, nf4=False, output=CHECKPOINT):
    from open_language import Camera, OpenPolicy, objects

    if nf4 and Path(output).resolve() == CHECKPOINT.resolve():
        raise ValueError("Quantized encoders require a separate checkpoint")
    policy = OpenPolicy(model_path, nf4=nf4)
    embeddings, labels, actions, features = [], [], [], []
    rng = np.random.default_rng(786)
    for scene in ("mixed", "static_pick", PUSH):
        task = PUSH if scene == "mixed" else scene
        model = make_model(task, mixed=scene == "mixed", gripper="unitree")
        camera = Camera(model)
        try:
            for label, (branch, phrases) in enumerate(EXAMPLES.items()):
                for index, phrase in enumerate(phrases):
                    data, _ = initialize(model, task, 100 + index)
                    objects_seen = objects(camera, data)
                    z = policy.embedding(policy.batch(phrase, views(camera, data), objects_seen))
                    embeddings.append(z)
                    direct_objects = ("cube", "tee", None, None, "cube", "tee")
                    required = {"pick": "cube", "push": "tee"}.get(branch)
                    if branch == "direct":
                        required = direct_objects[index]
                    missing = required is not None and required not in objects_seen
                    labels.append(BRANCHES.index("reject") if missing else label)
                    if branch != "direct" or missing:
                        continue
                    if required is not None:
                        top = 0.348 if required == "cube" else 0.317
                        goals = [
                            np.r_[objects_seen[required], top + (0.06 if index == 1 else 0.08)]
                        ]
                    else:
                        start = data.site("tcp").xpos.copy()
                        goals = (
                            [start + [0, 0, 0.02]]
                            if index == 2
                            else [start + [0, 0, -0.02], start + [-0.01, 0, -0.02]]
                        )
                    for goal in goals:
                        for error, tracking, commands in demonstrate(model, data, goal):
                            features.append(action_features(error, z, tracking))
                            actions.append(commands)

            # Parameterized utterances supply grounded demonstrations along all axes.
            for index in range(48):
                data, _ = initialize(model, task, 200 + index)
                offset = rng.integers(-6, 7, 3)
                phrase = f"末端相对移动，X、Y、Z 位移依次为 {offset.tolist()} 厘米。"
                z = policy.embedding(
                    policy.batch(phrase, views(camera, data), objects(camera, data))
                )
                goal = data.site("tcp").xpos.copy() + offset / 100
                for error, tracking, commands in demonstrate(model, data, goal):
                    features.append(action_features(error, z, tracking))
                    actions.append(commands)
        finally:
            camera.renderer.close()
    embeddings = np.asarray(embeddings)
    distances = ((embeddings[:, None] - embeddings[None, :]) ** 2).sum(axis=2)
    bandwidth = np.median(distances[distances > 0])
    kernel = np.exp(-distances / bandwidth)
    classifier = np.linalg.solve(kernel + 0.01 * np.eye(len(labels)), np.eye(4)[labels])
    features = np.asarray(features)
    action = np.linalg.solve(
        features.T @ features + 0.05 * np.eye(features.shape[1]), features.T @ np.asarray(actions)
    )
    np.savez(
        output,
        embeddings=embeddings,
        classifier=classifier,
        bandwidth=bandwidth,
        action_chunk=action,
        encoder=Path(model_path).name,
        quantization="nf4" if nf4 else "bf16",
    )


if __name__ == "__main__":
    import argparse

    from open_language import DEFAULT_MODEL

    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--nf4", action="store_true")
    parser.add_argument("--output", type=Path, default=CHECKPOINT)
    args = parser.parse_args()
    fit(args.model, nf4=args.nf4, output=args.output)
