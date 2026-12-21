# Z1 实机与原生 MuJoCo Viewer 接口

## OpenMV 空载高位对准

在项目根目录执行 `./qwen_real.sh --model 4b --hover-only --record`。在[实机窗口](实机夹取.md#仅空载高位对准和录像)点击「生成高位路径」，核对整臂范围和急停后点击「执行 · 仅高位对准」。夹爪保持开度，末端目标高度为基座面上方 120 mm。40 mm 是高位路径的水平目标漂移阈值，不能用作抓取精度。

**12 月 20 日晚**，25 次空载启动均未到达目标。J3 在多个区间几乎不动，须先查明原因，避免用反复点击累积运动。新版在空载对准和抓取接近阶段根据六轴反馈减速，显示「等待追上，保留路径」时不用重按。详见[逐次记录与离线复查](logs/explicit/live-20261220/README.md)。

点击「结束录像」保存带编码器读数的 MP4 和原始图像。在仓库根目录运行 `./qwen_twin.sh --export-camera` 另存纯实拍。旧录像可指定 `./qwen_twin.sh --export-camera experiments/sim2real/logs/real-时间戳.frames`。

## 实机连续跟随黄色方块（闭环）

在仓库根目录运行：

```bash
./qwen_real.sh --model 4b --follow-yellow --record
```

- 支持自然语言直接启动，不需要按键：在 `--follow-yellow` 窗口或普通 `./qwen_real.sh --model 4b --record` 输入「跟着黄色方块」「开始跟随黄色方块」「帮我实时跟踪黄色小方块」「跟随移动的黄色方块」等；停止说「停止跟随」「别跟了」「取消跟随」或按停止键。
- 支持手势条件触发：输入「如果我出剪刀手就指向黄色方块」「看到我比耶就对准黄色小方块」「如果我握拳就回到原位」「看到我张开手掌就停止/保持」「握拳就指向黄色方块」等条件句后进入等待（120 s 超时），不立即运动；相机在 1 s 窗口内累计 3 帧、跨度 ≥0.25 s 识别到目标手势（置信度 ≥0.55，手部检测阈值 0.35）时触发。
- 支持的条件动作：`point` 指向/跟随黄色方块（触发时黄块暂缺时最多等 10 s）、`home` 回到原位（J1–J6 回到 Link 首次反馈记录的上电初始位，J7 保持当前开度，用 `--follow-rate` 限速经 `Link.retarget` 返回）、`hold` 保持当前位置并停止跟随/回原位。等待期间说「取消」或发送其他指令会取消等待。
- 允许的手势：剪刀手 Victory、握拳 Closed_Fist、张开手掌 Open_Palm、竖起食指 Pointing_Up、竖大拇指 Thumb_Up、大拇指向下 Thumb_Down、我爱你手势。对 Victory/Closed_Fist/Open_Palm/Pointing_Up 额外用 21 个手部关键点做旋转/镜像不变判据（例如剪刀手=食指中指伸展、无名指小指弯曲；握拳=四指弯曲且拇指未外伸），分类器因手斜着/横着返回 `None` 时回退为 `0.80` 来源 `landmarks`。窗口显示最近标签/置信度/来源/手部检测与命中帧数，日志记录 `real_gesture_probe`。等待中说「取消」、停止类词或发送其他指令会取消等待；需要本地 gesture_recognizer.task 模型。程序先调用 `Link.apply` 进入 JOINTCTRL，再由 OpenMV 固定孔阵 + 黄块六点 PnP 取得基座系位置，每帧做 URDF 末端逆解，通过 `Link.retarget(..., rate=..., accel=...)` 以 250 Hz 限速链路持续下发关节参考。`--follow-yellow` 窗口另外提供「开始跟随黄块」按钮。
- 末端目标保持夹爪向下、位于基座安装面上方 120 mm；J7 保持启动时的开度。只做非接触高位跟随。
- 默认最大关节速度 20°/s、加速度 60°/s²，可用 `--follow-rate` 调整（2–40°/s）。点红色停止键、H/空格、`/hold`、输入「停止跟随/别跟了/取消跟随」才停止；发送其他指令也会先停止跟随再继续处理。
- 检测短暂丢失、目标超出工作区（X 0.20–0.60 m、Y ±0.35 m）或逆解暂不可达时**不退出**，而是 `hold()` 保持原位等待；检测恢复后自动继续跟随。
- 该入口只使用相机/编码器与显式 URDF 逆解，不调用 Qwen 的控制器选择槽位；未接入仿真中的随机摆动目标或 MPPI 控制器。
- VGA 跟踪改用 OpenMV JPEG 质量 90 采集脚本（`OpenMVCamera.start(vga=True, jpeg=True)`），本机实测采集由约 8–9 帧/s 提高到约 23 帧/s，经过跟踪处理后整体检测更新约 14–15 帧/s；`frame()` 自动解码 JPEG。如现场发现 JPEG 影响边缘/角点稳定性，可加 `--camera-rgb` 回退到 RGB565 原始帧。

## 随机移动黄块，只看 OpenMV

在仓库根目录运行 `./qwen_twin.sh --track`。按 Q 或 Esc 退出。此入口只用相机，不启动仿真、Qwen 或机械臂连接。需要日志时加 `--log /tmp/z1-track.jsonl`，文件名须未使用。加 `--reuse-camera` 只读取已运行的 VGA 流。

蓝圈标记光学平台固定孔，青框和橙点表示黄块六点 PnP，黄框表示轮廓估计或仅有二维检测。底座和孔阵丢失时，窗口停止显示三维坐标。方块或蓝板换位置不需要重测。手动摆物前先切断机械臂动力。

“光流引导六边”表示从上一帧找搜索位置，“轮廓引导六边”表示从当前凸包开始。两者每帧都重新测六条边。用 `./qwen_twin.sh --track --outline-only` 单独比较轮廓估计。这个入口不用黄块 PnP，固定孔阵仍用于估算相机位置，结果只供显示。

已有实拍目录时，从仓库根目录运行下列命令。输出目录必须是新目录。可选的 CSRT 只跟踪二维框，框重叠度不能证明三维精度。查看[本次数据与失败原因](logs/explicit/live-20261220/README.md)。

```bash
./qwen_twin.sh --compare-camera --csrt --out /tmp/z1-cube-compare \
    experiments/sim2real/logs/real-20261220-120217*.frames
```

实机对话 `./qwen_real.sh --model 4b --record` 使用同一套定位。两个入口分开运行。标称孔距 25.4 mm，黄块标称边长 50 mm。默认内参是估计值，可用 `--intrinsics K.json` 指定旋转后 VGA 图像的内参。坐标表示方块中心，不能当作独立实测的抓取工位。详见[现场定位记录](logs/explicit/live-20261218/grid-only/README.md)。

## 只查实机，不启动仿真

已有厂家 `z1_ctrl` 运行时，在仓库根目录执行以下任一命令。它会短时监听本机 8072，输出七轴实测角、控制器状态和相对厂家 `startFlat` 的六轴偏差，不发送运动指令。使用 `--out 新文件.json` 可另存结果。

```bash
./qwen_twin.sh --status
./qwen_twin.sh --status --camera
```

第二条复用已运行的 OpenMV VGA 图像流，不改写固件或启动相机脚本。现场检查以底座安装板和光学平台固定孔定位，不使用活动肩部。视觉估计未授权运动。若提示 8072 被占用，保留现有控制客户端，不要并行启动另一个控制端。只读客户端不会维持 SDK 心跳。

[12 月 18 日实机回位记录](logs/explicit/live-20261218/README.md)中 J3 未通过精确到位验收。没有配置上电自动运动。`--observe`、`--home-check` 和 `--home-view` 会使用模型，现场只查实机时使用上面两条命令。

## 显式孪生入口（12 月 17 日）

以下命令在项目根目录运行。[规划](../../规划.md)和[实验报告](logs/explicit/README.md)分别说明架构与验证范围。新入口不加载原动作头，未接入实机下发。

|用途|命令|
|---|---|
|实时看实机并对话，确认目标后另开 MuJoCo 预演| `./qwen_twin.sh --observe --preview` |
|原生 Viewer 看 OpenMV 和 Z1 反馈，终端问答| `./qwen_twin.sh --observe --chat` |
|只看相机，不占 Z1 端口| `./qwen_twin.sh --observe --camera-only --raw` |
|不访问设备，按原时序回放现场录像| `./qwen_twin.sh --observe --input experiments/sim2real/logs/explicit/live-20261217/synced` |
|完全离线，通过本地 4B 解释目标并回放仿真| `./qwen_twin.sh --question '把黄色小方块拿起来晃两下' --viewer` |
|离线跳过 Qwen，检查夹持动力学| `./qwen_twin.sh --demo cube --viewer` |
|实拍静态布局初始化的三项离线试验| `./qwen_twin.sh --field --simulate --model 4b --render` |
|在已保存的实拍布局中自由提问并预演| `./qwen_twin.sh --field --question '把它拿起来' --answer '黄色小方块' --viewer` |
|控制器选择与参数对照（离线）| `./qwen_twin.sh --evaluate routing` |
|运行新模块测试| `./qwen_twin.sh --check` |

### Qwen 选择控制方案与参数（离线孪生）

`twin/language.py` 在原有任务字段后增加受限字段 `controller`（`auto` / `mpc` / `mppi`）和 `params`（`horizon`、`control_hz`、`samples`、`temperature`）。Qwen 通过单 token 约束槽位读取“慢而精的静态抓取”“快而不精的动态追踪”或显式的 MPC/MPPI 说法；`twin/semantics.py` 同时用文本规则核对控制器名称、窗口、频率和采样数，冲突或越限时改为澄清追问。`auto` 默认解析为 MPC。

- `twin/params.py` 白名单限制参数：MPC 窗口 6–24 步、控制频率 10–40 Hz，且预测时域至少 0.5 秒；只给频率时按约 0.6 秒自动放大窗口。MPPI 窗口 4–20 步、采样 32–256、温度 0.1–5.0。
- `twin/mpc.py`（OSQP 关节速度 MPC）与 `twin/mppi.py`（7 通道关节速度采样 MPPI）共用 `Goal`/`World`/`Trial` 接口；`Trial` 按 `Decision.controller` 实例化控制器，并把 `controller` 和 `controller_config` 写入报告。
- MPPI 在目标附近按位姿误差自动缩小采样方差，第一步仍须通过关节限位、速率、奇异性和规划场景接触检查。参数只进入离线孪生仿真，未接入 `qwen_real.sh` 实机下发。
- 语言回归新增 7 条控制器/参数句（4B 合计 22 条全部符合）；`./qwen_twin.sh --evaluate routing` 对 MPC/MPPI、参数变体及移动目标跟踪做离线闭环对照。加 `--render` 会在 `logs/explicit/control/` 生成带控制器/窗口/采样标注的 `routing_*.mp4` 与末帧 PNG；手势条件任务可用 `./qwen_twin.sh --question '如果我出剪刀手就把快递盒递给我' --gesture-sample --model 4b --render` 录制。手势由 `scene_watch.py` 的静态手势分类触发（剪刀手、握拳、张开手掌等），不是连续跟随人手。
- 此前的末端跟踪基线 [`experiments/z1_tracking.py`](../../z1_tracking.py) 已有任务空间 `mppi_50hz`（50 Hz、128×10 速度采样，积分运动学评分）；真值观测记录在 `experiments/tracking.csv`，相机观测在 `tracking_camera.csv`。它对静态目标 RMSE 更低，但关节加速度和移动目标跟踪不如 50 Hz 预测反馈。当前孪生的 `twin/mppi.py` 是同一思想在 7 通道关节速度、显式 `World` 碰撞/限位和 `Goal` 接口上的实现，并把移动目标用例纳入 `routing` 对照。
- `./qwen_twin.sh --question '黄色方块会在桌面上来回滑动，请夹爪悬停在它上方跟住它。请自行决定控制方法、预测窗口、控制频率和采样数。' --model 4b --moving --render --output <前缀>` 可录制 Qwen 自主选择控制器与参数的移动方块跟踪视频；`--moving` 使用 `SlidingTarget` 随机多航点摆动，默认 10 s，可用 `--motion-seconds`、`--motion-seed` 调整，只验证非接触悬停。画面会显示 Qwen 所选控制器与 `horizon/control_hz/samples`。

观察前断开 OpenMV IDE 和其他相机程序，保留正在运行的厂家控制器。OpenMV 通过 USB 调试串口取图，默认 `/dev/ttyACM0`。程序先读现有帧，若没有输出可在 RAM 启动 VGA 脚本。`--restart-camera` 会主动替换当前 RAM 脚本，不刷固件。只有一个程序能占用本机 UDP 8072。关闭原来的对话或 viewer 后再启动，若仅想看相机可用 `--camera-only`。无匹配反馈时隐藏机械臂。画面中 J7 为编码器有符号角。

窗口中按 `I` 切换画面大小，`C` 切换自由视角和估计机位，`Q` 退出。加 `--camera-view` 可直接进入估计机位。终端输入 `/看图 蓝板上有什么？`、`/状态`、`/取消`、`exit`。普通指令只显示意图，遇到追问可补充目标。只读程序不执行动作。连续对话记录在 `logs/explicit/dialogues/`，默认不保存原图。

`--preview` 已含对话。第一个窗口持续显示真实反馈，收到明确任务后复制当前可见布局，从虚拟 HOME 独立求解，在标有 `SIMULATION ONLY` 的第二个原生窗口回放。输入“把黄色小方块拿起来晃两下”可测试。预演期间相机继续取图，物体运动在虚拟场景内跟踪。现场新图不会拖动已开始预演的虚拟物体。预演不排队，输入 `/取消` 可撤销等待或终止预演。输入 `exit` 退出两窗。

“如果我出剪刀手就拿快递盒递给我”只等待随后连续出现的手势。至少 3 帧、跨度至少 0.25 秒，遮挡、换代或超时需重发。无真实手势时不会自动用样本代替。交接只在模拟区域内保持夹持。

离线体验完整交互可运行 `./qwen_twin.sh --observe --preview --input experiments/sim2real/logs/explicit/live-20261217/measured`。交互式回放结束后停在标明 `REPLAY PAUSED` 的末帧，仍可提问和预演，静帧不能充当手势。单条 `--field --question` 默认使用该录像的首个完整配对布局。另加 `--input` 可指定自己的录像。结果写到 `logs/explicit/previews/`。可用 `./qwen_twin.sh --replay 文件路径.json --render` 导出仿真视频。

录制会保留原图及反馈，路径须为新目录。界面优先显示最新图，`superseded` 记录显示队列覆写次数。录像在显示队列之前落盘。以下最后一条只用于完整双目标录像，动态仿真从独立 HOME 姿态开始。

```bash
run="experiments/sim2real/logs/explicit/field-$(date +%Y%m%d-%H%M%S)"
./qwen_twin.sh --observe --record "$run" --frames 120
./qwen_twin.sh --field --input "$run"
./qwen_twin.sh --field --input "$run" --simulate --model 4b --render
```

本机使用 `~/.local/share/z1-open-vla/bin/python` 和单独的 `~/.local/share/z1-twin/extras`。已有完整环境无需重复安装。换机时可用 `Z1_TWIN_PYTHON` 指定含 MuJoCo、NumPy、SciPy、Torch 等依赖的解释器，运行 `./qwen_twin.sh --setup` 补充 OpenCV contrib 和 OSQP。模型和手势样本仍需本地缓存。默认 4B NF4，`--model 2b` 可切换。不要同时启动多个模型进程。

### 用 OpenMV 标定内参

1. 将 [A4 标定板](OpenMV-9x6-20mm-A4.pdf)横向按实际尺寸打印，关闭“适应页面”。检查下方 100 mm 线段和实际单格长度。棋盘是 9×6 个内角点，标称格长 20 mm。
2. 固定相机焦距及图像方向。在与机械臂运动隔离的区域展示平整棋盘，覆盖画面四角、中心、近远距离、左右及上下倾斜，保持整板可见。建议取得 15–25 个清晰视角。每个姿态停留片刻。此处只用相机，不需启动 Z1。
3. 在根目录依次运行以下命令。若实际单格有差异，改用实测毫米数。输入目录只读取录像清单中的原图。输出须为新文件。

```bash
run="experiments/sim2real/logs/explicit/calib-$(date +%Y%m%d-%H%M%S)"
./qwen_twin.sh --observe --camera-only --raw --record "$run" --frames 240
python3 experiments/sim2real/calibrate_camera.py --square-mm 20 --out "$run/K.json" "$run"
./qwen_twin.sh --field --intrinsics "$run/K.json" --out "$run/recheck"
```

最后一条在原始静止片段上重算 PnP，前提是焦距、成像模式相同。比较 `recheck/summary.json` 中的 `held_out_wrist`、`rms_px`、板边夹角和原始结果。实时使用 `./qwen_twin.sh --observe --intrinsics "$run/K.json"`。如固定参考检查失效，需重新建立外参和外观参考。

工具采用 [OpenCV 相机标定](https://docs.opencv.org/4.x/dc/dbb/tutorial_py_calibration.html)和[多视角平面标定](https://www.microsoft.com/en-us/research/publication/a-flexible-new-technique-for-camera-calibration/)。按角点位移去重，少于 8 个视角或估算姿态跨度小于 12° 时不写参数。这两项为本项目的筛选条件。每次留出约四分之一视角，仅在这些视角求解外参并统计重投影误差。内参文件不含基座外参，无法证明实机定位精度。

## 原 A2.0 对话与手动确认入口

在项目根目录任选一个入口。两者都用 OpenMV 和原生 MuJoCo Viewer。实机窗口以固定底座和光学平台孔阵估计物体位置。先关闭旧对话窗口再切换，保留厂家控制器即可。

| 入口 | 图像与动作 |
| --- | --- |
| `./qwen_sim.sh` | Qwen 看 OpenMV 实拍画面。通过预检后在 MuJoCo 中自动执行，使用模拟关节反馈，不启动厂家控制器，不连接机械臂。加 `--manual` 可改为逐次确认。 |
| `./qwen_real.sh --model 4b` | 4B NF4 接收自然语言和 OpenMV 画面。普通末端位移和夹爪指令预览通过后点「执行预览目标」或在 Viewer 按 Enter。黄块夹取仅由窗口的分段执行按钮启动。 |
| `./qwen_real.sh` | 默认 2B，保留原有动作头与手动预览。 |
| `./qwen_real.sh --record` | 同一实机入口，首条对话开始录制。点击「结束录像」保存到 `experiments/sim2real/logs/real-*.mp4`。 |

实机相机预览中，黄框表示轮廓候选，绿框表示角点定位通过。模板不匹配时，系统尝试从两个可见侧面提取六个外轮廓顶点并求解 PnP。仅看见一个正面时，半透明方块只用于显示。相机参考未稳定时只显示二维框。输入“夹爪指向黄色方块”可查看基座系悬停目标，默认朝下并高于方块顶面 8 cm。视觉对准只检查定位与终点逆解，不会下发运动。详见[黄块定位与对话回放](logs/explicit/live-20261218/cube-visibility/README.md)。

同一时间只开一个实机窗口。可输入“黄色方块在哪”“末端沿 Z 轴向上移动 5 毫米”或 `/status`。在实机窗口点击「开始录像」，也可在启动命令末尾加 `--record` 从首条输入开始录制。明示的夹爪开度和末端位移要求新鲜相机帧、有效关节反馈和路径检查。夹爪「再张开」取相对增量，「张开到」取绝对开度。输入“停止”会直接请求控制器保持。

[4B 实机夹取入口](实机夹取.md)支持「夹起黄色方块」和「拿起黄色方块晃两下」。黄色路径仅供预览。绿色路径且本段按钮可用时，点击启动当前段。仍需独立实测位置，尚无实机带载成功记录。

录像开关独立于运动控制，结束录像不会停止机械臂。MP4 按 10 fps 编码，会重复画面。核对离桌和往返请用同名 `.frames/` 中的无字幕 PNG。每张图按相机到达时间配对，`frames.jsonl` 记录指令、单调时钟秒数、七轴角度（rad）、J7 力矩（N·m）、角速度（rad/s）及随动候选。反馈与画面相差超过 55 ms 时角度留空。主机收帧时间不等于曝光时间。`summary.json` 统计写盘队列丢帧，不含相机本身漏帧。该录像改动尚未联机验证。

[课堂演示剪辑](logs/Z1-课堂演示-1217-1218.mp4)按顺序展示实机空载开爪、实拍单帧识别、独立的 MuJoCo 抓取与晃动。三段来自不同时间。

在 `qwen_sim.sh` 中，真实相机画面不会随虚拟机械臂运动。该入口验证指令解析、运动学和关节跟随。可以先问“蓝板上有哪些物体？”，再在仿真中测试“夹爪再张开 25 度”。要复现显式孪生接触实验请用上文的 `qwen_twin.sh`。

### 分层路径与控制模式

仿真中，“夹爪指向黄色方块”表示移至方块正上方、夹爪朝下，默认高出顶面 8 cm。“复位关节”和“回到原位”表示 J1–J6 清零，夹爪开度保持不变。复位直接设置仿真状态。

也可以先问“黄色方块在哪”，再说“夹爪移动到那里就行”。系统只在下一轮沿用已确认的物体 ID，最长保留 120 秒，位置取新图像。ID 改变、丢失、目标过期或类别复核不一致时需重新指定。停止与重载清除指代。相机和基座没有可执行的对准技能。

实机和仿真的实验台模型共用有限金属台面、蓝板和底箱。夹爪越过金属台边可进入基座系负 Z。布局文件里的 −90 mm 是展示用板高，抓取预览用当前物块底面估计，正式分段检查用登记的工位高度。纸盒和方块是显示代理，抓取规划另查目标与障碍间隙。[下探起点](logs/desk-start.png)与[下探终点](logs/desk-down.png)来自历史仿真回放。

在 `./qwen_sim.sh` 中逐条输入以下指令，每次等程序报告完成。

| 输入 | 预期行为 |
| --- | --- |
| 恢复到0位 | 仿真直接重置 J1–J6，保留夹爪角度。该操作不产生实机可用的回零轨迹。 |
| 把夹爪对准物块 | Qwen 从当前实例选择方块，规划接近和上方对准。默认顶面上方 8 cm，夹爪保持原开度。 |
| 把夹爪对准快递盒 | 根据当前纸盒实例重新求解。画面中须有唯一匹配目标。 |
| 把夹爪伸至黄色立方体前 | 暂按基座一侧解读。在顶面上方 8 cm，越过朝基座一侧的轮廓边界 3 cm，保持夹爪开度。 |
| 打开夹爪至 40 度 | 绝对开度为 40°。“张开夹爪 30 度”按当前开度增加 30°。 |
| 合上夹爪、合拢夹爪、使夹爪归零 | 都只请求夹爪闭合，保留其他关节角度。 |

Qwen 输出实例 ID、路径阶段和高度。下层使用已有技能分类头、四步动作头和阻尼逆运动学。仿真默认 `--controller auto`，需要转向和接近时先跟随关节目标，再用动作头生成末端增量。参考误差小于等于 5 mm 或预测无法推进时使用解析伺服精调。模式切换条件由程序定义。可用 `./qwen_sim.sh --controller action-head` 或 `./qwen_sim.sh --controller servo` 固定末端控制器作对照。

对准使用未标定的估计位置，仅限仿真。目标消失或估计偏移超过 15 mm 时立即暂停，320 ms 内同一目标恢复才继续。否则中止并等待新指令。显示插值不参与控制。实机仍按原来的手动确认和固定控制器运行，禁止视觉对准与仿真复位。

查看 JSONL 的 `model_answer.source_plan`、`skill_preflight.lower_branch`、`telemetry.control_mode` 和 `execution_metrics.mode_history`，可区分高层路径、下层分支、控制模式和反馈结果。

A2.0 仿真的下层通过 `model_answer.policy_input` 接收高层核对过的任务与已复核实例列表。接近阶段按各轴最大位移同步插值，预检和执行采用相同路径。保留关节限位、碰撞检查和技能冲突拒绝。

需要逐句复现实验时运行 `./qwen_sim.sh --save-frames`。仅在提交问题时把对应原始 RGB 帧写到本地 `logs/chat-日期-时间-frames/`，通过 `scene_input.frame_file` 查找。默认不保存图像。仿真与实机使用相同的自然语言开度校验，视觉定位与自动切换只在仿真开放。

## Qwen 加载与手动执行

只开一个对话窗口。遇到「Qwen 不可用」时，用 `nvidia-smi` 查看显存占用，关闭重复的对话窗口，保留厂家控制器。在原窗口点「重载 Qwen」或输入 `/reload`，等待模型就绪和相机在线，再重新输入本轮任务。重载不重放旧任务，会重置对话历史。窗口异常结束时，Linux 会通知其模型子进程退出。

使用下方 `--manual --parcel` 入口时，输入框回车发送文字。先核对夹爪开度或基座系 XYZ 逐段位移、起点和终点，再点「执行预览目标」或在 MuJoCo 窗口按 Enter。夹爪“再张开 25 度”按当前开度累加，“张开到 25 度”按绝对开度计算。末端反馈取自编码器和模型正运动学。当前板面估计仅供观察，按物体抓取、推送和悬停尚未开放。

## 2026-12-16 下午更新 · 蓝板双物体跟踪与补帧

在项目根目录任选一个入口。要对话时只需启动第二条命令，已经包含原生 Viewer。新版只读观察窗口会收到默认实机对话入口的交接请求，保存记录后退出。旧窗口、独立 viewer 或另一对话进程需要先手动关闭。保留厂家 `z1_ctrl`。

```bash
# OpenMV + 原生 MuJoCo + 真实 Z1 编码器。只观察，没有执行命令的按键
python3 experiments/sim2real/observe_board.py --viewer --encoders

# 实时 OpenMV + Qwen + 实机预览，已有动作需单独点击执行
bash experiments/sim2real/start_chat.sh --manual --parcel

# 仅从已保存的同一帧重建，不占用任何设备
MUJOCO_GL=egl python3 experiments/sim2real/preview_lab.py --observation experiments/sim2real/logs/board-test-v2/observed.json --camera top --output /tmp/board-top.png
```

只使用摄像头时省略 `--encoders`。观察窗口关闭或 Ctrl+C 结束记录。指定 `--frames 100` 可定量复测。每次记录写入新的 `logs/board-日期-时间/`。程序运行时 `latest.json` 是最新结果，结束后变成 offline。保留的 `observed.png` 和 `observed.json` 是最后一次成功观测的历史快照。

可以问“画面中有哪些物品？列出编号”。几何线程用颜色、轮廓和标称尺寸跟踪快递盒与黄色立方体。对话时本地 Qwen3-VL 复核裁剪图，按实例缓存不超过 2 秒，结合整帧与场景作答。遮挡、接触或同类多实例可能导致漏检。旧版仿真跟踪器使用 `lab_layout.json` 的 `board_pixels`，实拍默认使用固定孔阵和底座。

三帧确认后显示。MuJoCo 将物体显示延迟 130 ms，在观测之间插值。短暂漏检时半透明保留，上次检测超过 320 ms 后移除。原始 RGB、实机编码器、Qwen 输入和控制目标均不补帧。对话日志的 `model_answer.semantics` 包含复核类别。`size_source=user_measured` 标识人工提供的实测尺寸。见[实拍](logs/board-test-v2/observed.png)、[俯视重建](logs/board-test-v2/top.png)、[语义复核](logs/board-test-v2/qwen.json)及[技术日志](研发日志.md)。`openmv_fit` 保留上轮的画面对照参数，未完成相机标定。

## 2026-12-16：夹爪定量指令、首帧与相机布局

修改 Python 后须退出旧对话进程并重新打开。无需因本次修改重编译/重启厂家控制器；不要同时打开两个占用 UDP 8072 的客户端。

```bash
# 原生 MuJoCo 离线查看测量布局
python3 experiments/sim2real/viewer.py --lab-layout experiments/sim2real/lab_layout.json
# 实机对话 + 布局；先预览，点击执行后才发送任务
bash experiments/sim2real/start_chat.sh --manual --lab-layout experiments/sim2real/lab_layout.json
```

- 用户约定：“夹爪张开25度”是**相对当前开度增加25°**；“夹爪张开到25度”是从闭合零位计的**绝对开度25°**。“合拢10度”减少当前开度10°。例如已有30°时增加25°，目标就是55°。编码器关节角负向为打开，不能等同经标定的两指实际夹角。程序显示起始开度、目标与最终误差，越限拒绝，不裁成另一个角度。
- 只说“张开夹爪”仍使用默认45.84°开度；“合拢”以0°为目标。已有实测空载静差约0.48–0.84°，完成容差明确为1°，不靠增加夹持力追误差；这不承诺亚度精度或抓取成功。
- 实机/模拟反馈入口先等七轴有效反馈再打开三维窗口，5秒未收到则退出，不把零位显示成实测姿态。首帧包含夹爪；越限反馈只显示、禁止控制。`initial_feedback` 记录实测/渲染角，`startup` 记录源码 SHA-256；遥测中的 `render_feedback_error_deg` 应为0。
- 以新俯视图为准，+X 向左，+Y 向下。相机位于 `[-0.154,0.484,0.08] m`，名义 yaw 为 −60°，pitch 为 0°。40×40 cm 蓝板低于基座 9 cm，与金属桌边间距 22 cm。基座中心到金属桌边暂估 3.5 cm。

本轮测试：24项单元测试、10条本地Qwen语义回归、12个离线控制回归通过，其中2个使用实际Qwen输出与特征。控制回归使用MuJoCo运动学和合成的一阶编码器响应/固定偏差，**不是Z1动力学辨识或实机精度验收**。新版本仅做了实机只读首帧核对，尚未执行新的实机运动。

```bash
python3 -m unittest discover -s experiments/sim2real -p 'test_*.py'
~/.local/share/z1-open-vla/bin/python experiments/sim2real/check_task_language.py IMAGE.png
python3 experiments/sim2real/replay_regressions.py --language-results experiments/sim2real/logs/language-regression-20261216.json
MUJOCO_GL=egl python3 experiments/sim2real/preview_lab.py --feedback experiments/sim2real/logs/initial-feedback-20261216.json
```

错误定位、论文对应关系和剩余问题见[研发日志](研发日志.md)。

## 持续对话的 A2.0 / D 分层实机入口（2026-12-15 更新）

```bash
cd ~/机器人学课设
bash experiments/sim2real/start_chat.sh
```

此入口打开中文桌面对话窗、OpenMV 实时画面和原生 MuJoCo viewer。默认 A2.0、`action-head` 控制器、实机、检查后自动执行。厂家 `z1_ctrl` 未运行时脚本会另开终端启动。相机倒装时使用 `--rotate180`（启动脚本已包含）。直接运行 Python 可省略该参数。

```bash
# 不连接机械臂的模拟反馈（仍使用真实 OpenMV 和本地 Qwen）
~/.local/share/z1-open-vla/bin/python experiments/sim2real/robot_chat.py --rotate180
# 实机先看预览，再点击执行
bash experiments/sim2real/start_chat.sh --manual
# D 的训练技能头一致性检查；尚未验证真实单相机域的泛化能力
bash experiments/sim2real/start_chat.sh --group D --manual
# 解析伺服作为动作头的对照
bash experiments/sim2real/start_chat.sh --controller servo --manual
```

**分层关系**：Qwen3-VL 看真实图像并保留六轮文本对话，输出技能与任务空间参数；下层使用 `contact/z1_vla_heads.npz` 的四步动作头、`contact/run.py:Arm` 的阻尼雅可比逆解、模型路径检查、编码器反馈和 250 Hz SDK 位置指令。Qwen 不生成关节角。动作头在 50 Hz 调度下生成参考，末端参考限速 8 mm/s，关节实际下发参考上限仍为每轴 5°/s。真实控制频率受主机调度影响，不声称硬实时。

可直接输入不同措辞，例如“末端抬高一厘米”“沿机器人 X 轴正方向移动半厘米”“先下降五毫米，再沿 X 轴负方向移动五毫米”“张开夹爪”“你现在看到了什么”。只给模糊方向或没有距离时应询问。当前机械臂接近折叠限位，一些末端方向不可达，会在逆解阶段拒绝；不会为了执行而擅自回到仿真的 HOME 姿态。

- 普通聊天与低层执行分属独立进程，可在执行期间继续聊天。新动作在上一技能未完成时被拒绝；先停止再改令。
- “停止”“停下”、窗口停止按钮或 MuJoCo 的 H/空格直接请求低层保持，并取消未执行的旧回复。它依赖主机和通信，不能替代现场急停。
- MuJoCo 灰色实体显示编码器姿态，蓝线显示实际逐步下发的关节参考，橙线显示任务最终逆解目标。全程保持同一真实状态，不在新对话时重置机械臂。
- 完成信息来自编码器及模型正运动学。模型 TCP 误差阈值为 2 mm，尚未通过外部测量确认实际 TCP 精度；夹爪角度到位不代表抓住了物体。
- 检查包含关节范围、模型新增/加深接触、反馈新鲜度、任务过期和物理单位核对。模型接触检查使用凸包和初始接触基线，不代表已对现实障碍物完成避障。
- OpenMV 内外参和工具标定尚未完成。悬停到物体上方、抓取和推动可被理解，但不能在实机执行。原来的视觉伺服、混合 MPC 和 D 视觉目标头仍在仿真入口保留，不能把其中的桌面高度/目标坐标直接复制给实机。
- A2.0 是当前默认接入；D 额外使用原有训练分类头核对动作分支。B/RoboAgent、C/SmolVLA 依原方案仍是未适配的论文对照，并未伪装成可运行后端。

运行日志保存在 `experiments/sim2real/logs/chat-*.jsonl`，`status.json` 包含更新时间、当前任务、实测角、逐步指令、最终目标与 TCP。查看状态须检查时间戳；停止程序后状态文件可能保留最后一帧。纯关节诊断保留在 `--joint-diagnostics`，不是正常任务入口。

回归：`test_panel`、`test_chat_control`、`test_skill_runtime` 检查控制接口；`check_hierarchy.py IMAGE` 使用真实本地 VLM 与模拟关节反馈测试多种表达，不连接机械臂。旧标记检测测试 `test_cup_pose` 建议单独进程运行，以使用系统带 ArUco 的 OpenCV。

---


在仓库根目录运行。程序用 `mujoco.viewer.launch_passive` 打开 MuJoCo 自带的桌面窗口。展开右侧 **Control**，拖动 `joint1` 至 `joint6` 或 `jointGripper`。滑块范围来自厂家关节限位，角度单位为弧度，3° 约为 0.0524 rad。这里做关节姿态预览，通过正运动学更新模型。

```bash
python3 experiments/sim2real/viewer.py          # 离线预览
python3 experiments/sim2real/viewer.py --demo   # 模拟编码器反馈，试用按键
```

## 连接经典版 Z1 控制器

确认现场已具备运行条件，空载试验。从仓库根目录启动厂家控制器。它从工作目录的 `../config/` 读取配置，MCU 地址见 `config/config.xml`。

```bash
cd 开发工具/z1_controller-master
cmake -S . -B build
cmake --build build --target z1_ctrl -j2
cd build && ./z1_ctrl
```

在同一台电脑的第二个终端，从仓库根目录运行 `python3 experiments/sim2real/viewer.py --real`。该入口使用经典 SDK 在本机的 UDP 8071/8072 端口，需要独占客户端端口。等待终端提示“已连接 · 仅观察”。首帧反馈会把滑块同步到实物当前角度。

- 首帧有效反馈到达后显示 **Encoder pose**，夹爪随实测角显示。先按 **M** 切换到 **Target preview**，再拖动 Control 滑块设置预览目标。
- **Enter** 将当前目标交给 Z1 限速跟随，并将原生视图切换到编码器实测姿态。
- **M** 切换目标预览和实测姿态，可在同一相机角度下比对。
- **H** 将当前实测角设为保持目标。该操作依赖通信；紧急情况使用现场急停。

按键在 viewer 的三维视图区使用。可一次提交各轴标称限位内的目标，指令每轴最多递增 5°/s。实测角与当前渐变指令相差超过 10° 时撤销跟随。预览不做避障。反馈超时后撤销跟随；实测视图冻结最后一帧，并标出 NO FEEDBACK。恢复后须重新按 Enter。退出前将实物置于实验室规定的可断控姿态。

## 接入自己的 Python 程序

```python
from experiments.sim2real.viewer import JointBridge

bridge = JointBridge()
bridge.data.ctrl[0] = 0.0524  # J1 目标，rad
bridge.update()               # 更新 qpos 和连杆位姿
```

`bridge.model` 和 `bridge.data` 是标准的 `MjModel` 和 `MjData`，可直接传给 MuJoCo viewer。连接模式中 `bridge.measured` 为七个实测角，缺少有效反馈时为 `None`。运行 `cd experiments/sim2real && python3 -m unittest test_panel` 可离线检查七轴映射、预览与回读切换及反馈超时。

## 绿色保温杯的多姿态跟踪

在仓库根目录运行。两种模式均保留 MuJoCo 原生 Control 关节滑块，仅观测，不下发电机指令。

```bash
python3 experiments/sim2real/cup_twin.py --debug
python3 experiments/sim2real/cup_twin.py --markers --debug
```

第一条以旋转外接矩形拟合金属绿杯身。调试窗口显示绿色掩膜，可以观察反光和背景误检。可横放或在画面内倾斜，深度只是已知直径近似；没有纹理的圆柱绕自身轴转动不可观测。从遮挡轮廓不能可靠区分底和盖、向前和向后倾斜。这个模式只适合预览。

第二条使用 [标记打印页](cup-markers.pdf)。原尺寸打印，用尺测量黑框，杯上各黑框宽 35 mm，基座参考框宽 50 mm。保留白边，标记必须平整。杯坐标原点在几何中心，+Z 指向杯盖。按以下几何安装，尺寸或安装位置不符要修改 `cup_pose.py` 的 FACES：

- 1 号居中贴杯盖，黑框上边定义杯的 +Y，右边为 +X。
- 2 号居中贴杯底，与 1 号的右边指向相同的杯 +X，上边指向杯 -Y。
- 3 号贴在平整小片上，位于杯身中部、-Y 侧，与圆柱相切，黑框上边朝杯盖，右边朝 +X。不要把纸绕着弧面粘贴。安装厚度也应计入偏移。
- 杯标签至少要清晰可见一个。遮挡与单面倾角歧义可能产生无效帧；同时看见两面时用所有角点共同求解。首次或突变需连续三帧一致。调试窗口显示实际识别的标签 ID。首次有效帧相对锚定，按 O 重设。

### 让机器人使用位姿

1. 固定镜头焦距、分辨率，保存至少八张从不同角度、覆盖画面不同位置的清晰棋盘照片。以下示例为 9×6 内角点、25 mm 方格，需替换为实测值。
2. 给基座参考标签 0 建立坐标系（原点为中心，+X 指向黑框右边，+Y 指向上边，+Z 为纸面朝外法向）。测量其相对 Z1 基座的位置与方向，在内参 JSON 中增加 4×4 矩阵 `T_base_ref`，它将参考标签坐标变换到基座坐标，平移单位为米。保持 0 号和杯上至少一个标签在视野中。
3. 运行以下命令，`--poses` 输出新的 JSONL 文件。每次采样包括主机读帧时刻、坐标系、有效标志和杯坐标系到输出坐标系的 4×4 矩阵。矩阵最后一列前三项是位置，第三列前三项是杯轴单位向量。机器人端只消费 `method=markers`、`frame=z1_base`、`calibrated=true`、`valid=true` 且新鲜的帧。反馈丢失会写 null。未标定时只是相机近似坐标，显示器中人为锚定的位置也不能用于抓取。

```bash
python3 experiments/sim2real/calibrate_camera.py --corners 9 6 --square-mm 25 --out intrinsics.json photos/*.png
python3 experiments/sim2real/cup_twin.py --markers --debug --calibration intrinsics.json --poses trial.jsonl
```

先把杯子放在几个已测量且未参与标定的位置，分别测竖直、横卧、倾斜时的位置偏差、杯轴误差、静止抖动和丢检率，再决定能否满足夹爪的容差。时间戳是主机接收时间，未补偿相机曝光及 USB 延迟。运行 `cd experiments/sim2real && python3 -m unittest test_cup_pose test_panel` 可检查合成标签、颜色轮廓、关节映射和异常观测。
