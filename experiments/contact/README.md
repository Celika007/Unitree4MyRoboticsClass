# 宇树 Z1 语言指令、抓放与 Push-T 接触实验

旧推动表使用历史覆盖率计算。修正后的配对回放、官方夹爪对照与无标记结果见 [Z1 任务验收](Z1_AUDIT.md)。

无载台标记跟踪、官方夹爪几何和学习式语言调度的结果与复现命令见[后续实验](FOLLOWUP.md)。

在仓库根目录运行下列命令。使用系统 Python，依赖 MuJoCo、NumPy、SciPy、OpenCV；语言入口另用 PyTorch。CPU 无显示器渲染可使用 OSMesa。实测结果见 [实验结果](RESULTS.md)。可直接播放 [静态抓放](static_pick.mp4)、[移动抓放](moving_pick.mp4) 或 [Push-T](push_t.mp4)。

```bash
export MUJOCO_GL=osmesa LP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
python3 experiments/contact/language.py --scene mixed --instruction '把T块推入黄色轮廓'
python3 experiments/contact/language.py --scene mixed --instruction '把红块抓起放入蓝圈'
python3 experiments/contact/language.py --scene moving_pick --instruction '抓起移动的红色方块并放入目标区' --video /tmp/z1_pick.mp4
python3 experiments/contact/run.py --camera --task push_t --policy mppi --seeds 1
```

## 场景与任务验收

`run.py` 读官方六轴 Z1 URDF，在腕端装配 `tool.xml` 的简化平行夹爪，并从 `scene.xml` 加载桌子、载台、物体与目标。方块和 T 块使用六自由度关节。运动载台通过摩擦带动方块，夹爪通过法向力与摩擦提起方块。目标区是无碰撞几何。机械臂接口以 50 Hz 下发逆解位置参考，物理步长 2 ms。实验夹爪与实验室宇树原装单活动指夹爪的运动学不同。

- **抓放**要求出现双指同时接触，2.85–3.45 s 的保持窗口内最低提升至少 45 mm。最后 0.35 s，松爪后的方块中心要持续位于半径 32 mm 的落区内，中心高度距桌面上的平放高度不超过 3 mm。
- **Push-T** 要求发生指端接触，收回推具后物体仍平放在桌面上，且最终目标面积覆盖率至少 80%。几何评分对两个 T 形的矩形分片做多边形求交。常规任务平移约 72 mm，同时随机化横向偏移与角度。大转角任务另加 ±30 mm 横向偏移和 ±0.65 rad 目标转角。该尺寸、阈值和初态分布为本课设自定义。
- **混合场景**同时摆放方块、T 块、蓝色落区和黄色轮廓。相同种子下，两条指令从相同物理状态和第一帧图像出发。除任务成败，还记录非目标物在整回合的最大平面位移。

## 语言、感知与控制

以下为 A1.0 基线。开放输入和动作头的实现见 [A2.0 与 D 组](OPEN_LANGUAGE.md)。上层在指令开始时运行一次。小型分类网络用本地构造的中文短语训练，通过单字和双字特征分辨抓放、推动、通用搬运和停止意图。视觉模块识别第一帧中的红块、绿 T 块，再结合意图选择技能或拒绝。混合场景中的“移动眼前物体”因目标不唯一而拒绝。本实验验证有限词表内的任务调度；通用预训练 VLA、开放世界选物、连续对话和任意目标区域尚待验证。

斜视相机用颜色和已知平面反投影估计方块位置，利用 T 块两枚色标估计平面位姿。`carrier_fusion` 在接近前估计方块相对载台标记的偏移，遮挡时用载台运动估计方块位置。这种方法假设闭爪前方块相对载台滑动较小。目标区坐标预先标定，评分始终使用仿真真值。

推动基线包括固定直推、横向和角度误差反馈、枚举九个接触速度的射击法 MPC，以及采样十六个速度、按代价加权更新的单控制段 MPPI。后两者在 MuJoCo 中预测 320 ms，每 200 ms 重规划。RGB 版本用视觉估计重新初始化预测中的 T 块。`recontact_mpc` 在射击法之后再允许两次抬手换边，预测新的触点和推动距离，总时长从 6 s 增到 9.2 s。离线滚动预测期间仿真时间暂停，`max_plan_ms` 记录每回合最长墙钟规划耗时。ROS 2 实验中物理继续运行。

## 复现批量对照

```bash
python3 experiments/contact/run.py
python3 experiments/contact/run.py --camera
python3 experiments/contact/run.py --task push_t --challenge
python3 experiments/contact/run.py --camera --task moving_pick --motion reverse --start 200
python3 experiments/contact/run.py --camera --task moving_pick --motion fast --start 200
python3 experiments/contact/run.py --camera --task moving_pick --policy carrier_fusion --delay-ms 300 --start 200
python3 experiments/contact/run.py --camera --task moving_pick --policy carrier_fusion --delay-ms 300 --compensate --start 200
python3 experiments/contact/friction.py
python3 experiments/contact/language.py
python3 experiments/contact/language.py --paired --seed 200
python3 experiments/contact/summarize.py
```

最后一条命令读取本目录已存的 CSV 和 JSON，重建结果表和对照图，额外依赖 Matplotlib。其余批量命令将逐回合数据写到标准输出。

常规配对用种子 100–109。另用 200–209 检验动态抓放和 MPPI 推动、速度与延迟变化及双物体指令。`fast` 把载台速度从 35 mm/s 提至 60 mm/s；`reverse` 在 1.16 s 翻转速度方向。延迟实验将已采集的观测延后 300 ms 送入控制器；补偿组用估计速度外推。摩擦实验固定执行射击法 MPC，将桌面滑动摩擦系数交替设为 0.18 或 1.05，对照固定模型、在线辨识及已知真值模型。辨识用相同控制输入回放五种摩擦假设，根据位姿预测误差选参。这个实验使用仿真状态观测和已知候选范围。

## ROS 2 桥接

在已加载 ROS 2 Humble 与本地 `mujoco_ros2_control` 工作空间的终端执行。脚本启动本地仿真、关节状态广播器和位置控制器，读取八个关节及 T 块里程计，经位置控制话题发送命令，结束时关闭本次启动的进程。独立运行试验时保持 ROS 域 97 空闲。

```bash
python3 experiments/contact/ros_push.py --seed 100 --policy recontact_mpc --output /tmp/z1_ros_result.json
python3 experiments/contact/ros_sim.py --export /tmp/z1_push_scene
```

第二条命令需要一个尚不存在的输出目录，生成可独立加载的完整 MJCF、桥接 URDF 和控制器 YAML。ROS 实时实验允许最多四次换边阶段，并在覆盖率达标后提前结束；它的时序、状态来源和预算与离线 RGB 实验不同。

## 与论文的关系

视觉慢决策、快执行对应 TIDAL 研究的时间尺度问题；本地摩擦实验检验了 CoRAL 所采用的在线物理参数辨识思路。这里使用独立实现、同一台 Z1 和共同初态，不能把本地得分记作两篇论文的复现成绩。RTC 对照还需要会输出扩散或流式动作块的策略。[TIDAL](https://arxiv.org/abs/2601.14945) · [CoRAL](https://arxiv.org/abs/2605.02600) · [RTC](https://arxiv.org/abs/2506.07339)
