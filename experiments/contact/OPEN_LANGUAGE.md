# Z1 开放语言分层控制实验

| 组别 | 指令和图像如何变成动作 | 当前用途 |
|---|---|---|
| A1.0 | 旧版字符特征和 RGB 分类器选取有限技能 | 原样保留的基线，入口为 `language.py --router learned` |
| A2.0 | 冻结的 Qwen3-VL-2B 接收自由文本和两幅 RGB，根据场景生成技能及连续参数 | 抓放和推动交给闭环控制器，空间移动使用 Z1 仿真示教拟合的动作头 |
| B | RoboAgent | 预留论文对照 |
| C | SmolVLA | 预留端到端对照 |
| D | 与 A2.0 共享骨干和动作头，另用训练的分类头选择抓放、推动、直接动作或拒绝，用视觉回归头给出接触任务目标 | SkilledVLA 思路的 Z1 轻量实现 |

## 在本机输入指令

从仓库根目录运行。省略最后的指令即可在终端逐条输入，空行退出。每条指令开启独立回合。两组对照使用相同初始状态和相同的高层输入。抓放场景可以指定 `--scene moving_pick`；混合桌面用 `--scene mixed`。

```bash
export MUJOCO_GL=egl OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
~/.local/share/z1-open-vla/bin/python experiments/contact/open_language.py \
  --group D --viewer --scene mixed '桌上绿色的丁字件歪了，推到黄色剪影里对齐。'
```

`--viewer` 打开 MuJoCo 原生窗口，渲染实际执行的仿真状态。省略时仍会生成模型输入使用的相机图像。输入可以用任意措辞。执行端支持把红块抓放到蓝圈、将 T 件推到黄框、在指定物体上方 5–13 厘米处悬停、沿机器人坐标系相对移动每段最多 12 厘米。也可连续给出 2–12 段位移，例如“先沿 Z 轴下降 3 厘米，再沿 Y 轴正向走 2 厘米”，各航点在同一回合执行。本入口不保持连续回合间的物体状态。

## 模型与训练数据

Qwen 权重位置为 `~/.cache/z1-models/Qwen3-VL-2B-Instruct`，模型版本为 `89644892e4d85e24eaac8bacfd4f463576704203`。本机环境继承系统 CUDA PyTorch、MuJoCo 和 OpenCV，另装 Transformers 4.57.3 与 Pillow 11.3。加载与推理均可离线运行。[Qwen 模型卡](https://huggingface.co/Qwen/Qwen3-VL-2B-Instruct)

- A2.0 和 D 每条指令读取两个相机画面和标定视觉检测结果。模型用预训练语言头对六个技能标签评分，悬停和位移类任务再解码连续参数。物体缺失、无效输出和越界参数会中止该回合。
- 直接动作头接收冻结的视觉语言特征及末端反馈，输出四步笛卡尔参考位移，每步 20 ms，再通过逆运动学驱动六个关节。该头在本地模拟示教上拟合。抓放和推动分别沿用视觉伺服和混合 MPC。
- D 的分类头使用三种场景和 24 条训练指令拟合。分类头与生成计划冲突时保持原位。连续目标头从双视角颜色掩膜的质心与二阶矩回归目标平面位姿。抓放采用估计的落点，推动还使用估计的偏航角；物理评分始终使用独立的场景目标。
- 本实验替换了大型骨干并冻结其参数，训练小型输出头。与原论文的机器人、数据和训练方法均有区别。官方 OpenVLA-OFT 权重尚未用于本实验。[SkilledVLA 论文](https://arxiv.org/abs/2611.41634) · [OpenVLA-OFT 项目](https://openvla-oft.github.io/)

## 复现

在上面的环境变量下执行。仓库附带头部权重，复跑评测仅需进入脚本目录、设置 Python 路径并执行最后一行。

```bash
cd experiments/contact
PY=~/.local/share/z1-open-vla/bin/python
"$PY" skilled_targets.py
"$PY" z1_vla_heads.py
"$PY" open_language.py --benchmark --seed 700 --seeds 3
```

测试指令在 `open_language.py` 的 `BENCHMARK` 中，分类头训练指令在 `z1_vla_heads.py` 的 `EXAMPLES` 中，动作头还使用带数值位移的示教。初次调试发现模型会给技能 JSON 附加解释，遂拆分标签与参数解码。`BENCHMARK` 用于开发对照，`HOLDOUT` 用新措辞和种子 800–801 做独立复核，可用 `--holdout --seed 800 --seeds 2` 重跑。接触技能的 raw 字段记录所选标签，连续任务记录参数原文。每行 JSON 同时记录解码结果、最终执行计划、物理结果、语言决策墙钟耗时和 PyTorch 分配显存峰值。正例须参数和物理结果同时正确；负例须保持不动。悬停和相对移动使用 15 mm 末端误差门槛。原始逐回合记录见 [open_language_trials.jsonl](open_language_trials.jsonl)。

## Z1 配对物理实验结果

| 分组 | 开发指令，11 条 × 3 个布局 | 独立复核，8 条 × 2 个布局 |
|---|---:|---:|
| A1.0 | 18/33 | 10/16 |
| A2.0 | 24/33 | 9/16 |
| D | 24/33 | 9/16 |

每组共 49 回合，三组共 147 回合。同一组内的布局重复使用相同措辞。开发集中 A2.0 和 D 均完成静态抓放 3/3、动态抓放 3/3、Push-T 3/3 和双航点运动 3/3。独立复核中两组均完成动态抓放 2/2、Push-T 2/2、11 cm 悬停 1/2。一次悬停虽解码正确，物理误差 21.91 mm 超过门槛。另有相对移动混淆、航点参数未解出、否定指令误触发推动。D 曾拦下 A2.0 误发的悬停动作，两组最终通过数相同。在这些场景上尚无 D 整体优于 A2.0 的证据。

独立复核的“绿色的那件先别碰，保持原位”在 A2.0 和 D 中均两次触发推动。本入口只连接 MuJoCo。开发集“沿 Z 轴向下走四厘米”三次被解成 Y 轴负向，说明语言解码与控制器精度需分别验证。

在 RTX 4060 Laptop 上使用 BF16、每次两张 224 × 160 的图、单回合推理。两组共享一次语言决策，日志的 `plan_s` 衡量模型前向与参数生成，排除控制器运行、相机采图和模型加载。49 次决策耗时中位数 0.225 s，PyTorch 分配显存峰值 4112 MiB，缓存分配器保留峰值 4146 MiB。原始数据为 [A1.0 开发集](open_language_a1.jsonl)、[A2.0/D 开发集](open_language_trials.jsonl)、[A1.0 独立复核](open_language_a1_holdout.jsonl)、[A2.0/D 独立复核](open_language_holdout.jsonl)。

## 视觉目标头的独立验证

种子 3000–3099 每次随机平移目标（每轴 ±33 mm），黄色 T 形轮廓额外随机旋转 ±0.45 rad。蓝圈与黄框各检测到 100/100。中心误差中位数均约 0.97 mm。T 形目标偏航绝对误差中位数 4.36°，最差 30.33°，有些场景仅凭中心位置无法判断推动能否成功。运行 `skilled_targets.py --evaluate` 可复算。[逐目标误差](skilled_target_trials.csv)
