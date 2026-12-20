# 机器人学课设阶段总结

更新于 2026-12-20

## 现场实机状态

当前现场范围为操作员点击后执行一次空载高位对准，保持夹爪开度。运行 `./qwen_real.sh --model 4b --hover-only --record`，详见[操作说明](experiments/sim2real/实机夹取.md#仅空载高位对准和录像)。Qwen 选目标实例，OpenMV 用底座和固定孔阵定位相机。路径 MPC 从七轴实测姿态起步，沿已检查的关节路径调速。末端目标在基座安装面上方 120 mm。

20 日 11:47 起步后 J3 跟随停滞。12:04 路径 MPC 试验因黄块观测中断而保持。15:39 的首次预览过期。18:58 至 19:02，操作员在同一客户端点击 25 次空载对准，13 次停滞，12 次跟踪偏差超限，均未到达。J3 多次在约 −8.32° 处几乎静止，需现场排查。晚间录像有效定位 1,799/1,805 帧。没有实机抓取或晃动成功记录。[现场录像、分次数据与对照](experiments/sim2real/logs/explicit/live-20261220/README.md)

20 日晚更新了高位及抓取接近段的路径调速，保留短时落后的原路径。已移除实机 Z=0 无限平面和全局 80 mm 下限，改用有限台面及物体几何。30 个归档场景均能算出负 Z 抓取与两次往返的参考路径。新版只做了离线回查，尚未在真实 Z1 执行。

最新现场流程不运行仿真。使用 `./qwen_twin.sh --status` 检查真实七轴，附加 `--camera` 同时核对已有 OpenMV 流。两者只接收 Z1 反馈。

完成一次空载相对张开和一次厂家 `backToStart()`。回位后核实为 PASSIVE，J3 约 −1.454°，距 `startFlat` 参考 −0.286° 仍偏约 −1.17°，未达到本次精度要求。没有开启自动上电回位、执行校准或让模型接管实机。[实测记录、原图与逐周期数据](experiments/sim2real/logs/explicit/live-20261218/README.md)

## 12 月 17 日的显式孪生分支

[显式数字孪生规划](规划.md)将语义目标、几何状态、夹持证据与滚动优化分开。用 `./qwen_twin.sh --observe --chat` 查看 OpenMV 实拍、Z1 七轴反馈并对话。该入口只读，现场复测保存 90 张图，90 张匹配到七轴。蓝板移动后使用固定光学台孔阵估算机位，方块距边的两条旧尺量值已撤回。独立标定和运动中精度待验证。

使用 `./qwen_twin.sh --demo cube --viewer` 离线查看接触仿真。实拍场景初始化的对准、摇动和模拟递送在独立 MuJoCo 内运行。[实验报告](experiments/sim2real/logs/explicit/README.md) · [操作说明](experiments/sim2real/README.md) · [现场截图](experiments/sim2real/logs/explicit/live-20261217/viewer-ready.png)

## 12 月 16 日及此前的原分支记录

19:02 仿真已支持按场景选择目标和跨轮指代，修复基座高度透明平面引起的四次下探误拦截。[三轮逐句回放与截图](experiments/sim2real/logs/summary-183521.md)记录 32 条独立测试。实机仍保留原保护面，未进行实机运动。

17:02 已复查 16:26 的语言与动作错位。[逐句回放](experiments/sim2real/logs/summary-162622.md)和[实时仿真](experiments/sim2real/logs/retest-162622/chat-20261216-165928.md)分开记录。后续可运行 `./qwen_sim.sh --save-frames` 将每次提问对应的 RGB 图保存在本地，方便复现。

16:06 仿真入口支持模拟 J1–J6 复位和视觉对准。Qwen 规划对象与路径，下层结合已训练技能头、动作头、解析伺服和逆解执行。[OpenMV 实时仿真](experiments/sim2real/logs/semantic-demo/chat-20261216-160453.md)已完成对准黄色立方体，保持原夹爪开度。实机尚未开放这两项技能。

在项目根目录运行 `./qwen_sim.sh` 进入 MuJoCo 仿真，或运行 `./qwen_real.sh` 进入 Z1 实机手动确认模式。两者共用 Qwen 和 OpenMV，相互切换前先退出原对话窗口。[启动说明](experiments/sim2real/README.md)

15:29 已支持实测尺寸纸盒和黄色立方体同时跟踪、MuJoCo 显示补帧及本地预训练 Qwen 语义复核。已验证从新版只读观察程序自动交接设备。[双目标实验记录](experiments/sim2real/研发日志.md)。

12 月 16 日下午已按俯视、正视标注修正蓝板与相机坐标，接入单个快递盒的实时几何估计、原生 MuJoCo 显示与 Qwen 同帧问答。真实 Z1 只读联调 100 帧，综合 8.36 帧/s。两视角估计的中心相差约 22 mm，尚未达到视觉抓取验收条件。查看[运行入口](experiments/sim2real/README.md)、[实验记录](experiments/sim2real/研发日志.md)和[方法与对照设计](研发日志.md)。

当前正在接通 **A2.0 分层实机入口**：Qwen VLM → 技能/任务参数 → 原四步动作头 → 阻尼逆运动学 → 编码器闭环与 SDK。默认入口为 `experiments/sim2real/robot_chat.py`，使用说明见 [分层入口](experiments/sim2real/README.md)，连续留痕见 [研发日志](研发日志.md)。

用户确认 OpenMV 尚未完成标定，当前先验证基座坐标末端运动、夹爪和持续对话。实机任务级 5 cm 上移已尝试但超时，不能计为成功。12月16日后续已修复定量夹爪参数、首帧等待并验证末端停滞修正：24项单元测试、10条本地Qwen语义回归、12项MuJoCo运动学/合成反馈回归通过；实机只读首帧七轴与渲染一致。**新版本实机动作与实际TCP精度尚未验证。** 已加入测量相机布局，详见[本轮技术日志](experiments/sim2real/研发日志.md)。以下为此前阶段记录，不能代替研发日志中的最新验证状态。

持续视觉对话入口已完成初步测试，见 [OpenMV 持续对话说明](OpenMVvisionWS/连接说明.md)。实测摄像头固件 4.6.0，320×240 USB 取图约 24 FPS。Qwen 能读取真实画面、保留对话并提出七轴目标，MuJoCo 内按 Enter 提交。完整界面已使用真实相机和模拟关节反馈跑通，实机语言控制及手眼标定仍待验证。

后续更新：已解除 viewer 单次目标最大 10° 的限制，跟随速度为每轴 5°/s，实测角与渐变指令相差超过 10° 时仍撤销跟随。OpenMV 已枚举为 `/dev/ttyACM0`，IDE 已安装，取图命令见 [OpenMV 连接说明](OpenMVvisionWS/连接说明.md)。下文为此前阶段记录。

## 总体目标

课设目标是面向宇树 Z1 的开放语言分层控制。高层模型理解自然语言和视觉，选择抓取、放置、推动或自由空间移动等技能，低层控制器负责实时视觉闭环、追踪和接触控制。所有实机动作都必须先在 MuJoCo 中验证。

## 已完成的仿真工作

- 建立了 Z1 六轴机械臂、Unitree 官方夹爪、动态红色方块、绿色 Push-T、目标区和双视角 MuJoCo 场景。
- 完成静态抓放、动态追踪抓放、Push-T、夹爪接触检测和多种低层控制器对照，包括 MPPI、神经动力学 MPC、混合 MPC 和 RGB 闭环。
- 旧有限输入系统保留为 A1.0。它使用字符特征和 RGB 分类器，入口在 `experiments/contact/language.py`。
- A2.0 使用本地 Qwen3-VL-2B 接收自由中文或英文和双视角 RGB。抓放和推动调用已有闭环控制器，悬停和位移调用 Z1 动作头。
- D 组实现了 SkilledVLA 风格的技能选择头、目标参数头和动作头。D 与 A2.0 共享视觉语言骨干，并将抓放目标、Push-T 位置和朝向交给低层控制。
- A2.0 和 D 在 MuJoCo 开发集均完成动态抓放 3/3、Push-T 3/3 和双航点移动 3/3。独立复核暴露了否定指令误触发、方向混淆和悬停误差问题，不能直接用于实机。
- 视觉目标回归头在 100 个新布局上检测成功率为 100/100，中心误差中位数约 0.97 mm。Push-T 偏航误差中位数 4.36°，最大 30.33°。
- 已下载并校验 Qwen3-VL-2B 权重。RTX 4060 Laptop 上 BF16 推理显存峰值约 4112 MiB，单次高层决策中位数约 0.225 s。

实验入口和逐回合结果见 [开放语言实验记录](experiments/contact/OPEN_LANGUAGE.md)。B 组 RoboAgent 的官方 Qwen2.5-VL-3B 检查点和 C 组 SmolVLA 已完成资料调研，但尚未完成 Z1 动作空间适配和同场景评测，因此没有计入上述结果。

## Z1 实机通信和 MuJoCo viewer

已完成有线通信验证。当前电脑有线网卡是 `enp7s0`，Z1 地址为 `192.168.123.110`，电脑临时地址为 `192.168.123.162/24`。实测 ping 0% 丢包，路由走 `enp7s0`。

厂家控制器和本地 viewer 的通路已打通。`z1_ctrl` 在 UDP 8071 提供状态，本地 viewer 使用 8072 接收状态并提交目标。viewer 可以显示编码器姿态，Enter 提交目标，M 切换目标预览和实测姿态，H 保持当前位置。

当前实测反馈约为 J2 −0.09°、J3 +1.99°、夹爪 +0.37°。J3 略高于模型标称上限 0°，J2 略低于模型下限 0°。这不是网络故障。viewer 已改为越界时显示实测姿态并锁定控制，避免把越界反馈当成可执行目标。J2 的初始目标会钳制到模型边界。越界期间不要按 Enter。

## 实机命令

先确认 Z1 已固定、绿灯常亮且蓝灯完成闪烁、周围无障碍。不要在未确认姿态和急停可用前发送运动目标。

```bash
# 有线网口配置和连通性，已创建持久化静态连接 Z1-lab
nmcli connection up Z1-lab
ping -I enp7s0 -c 3 192.168.123.110
ip route get 192.168.123.110

# 终端一，保持运行
cd ~/机器人学课设/开发工具/z1_controller-master/build
./z1_ctrl

# 终端二，MuJoCo 原生 viewer
cd ~/机器人学课设
python3 experiments/sim2real/viewer.py --real

# 停止控制时，在 viewer 终端按 Ctrl-C，再在 z1_ctrl 终端按 Ctrl-C
```

`carrier=1` 表示网线物理链路已建立。已确认原来的“有线连接 1”使用 DHCP，45 秒超时重试会清掉手工添加的地址，因此现在使用持久化静态连接 `Z1-lab`，IPv4 为 `192.168.123.162/24`，不提供默认路由。若路由仍走 Mihomo，暂停其 TUN 模式后重查。离线 viewer 测试命令是：

```bash
python3 experiments/sim2real/viewer.py
python3 experiments/sim2real/viewer.py --demo
cd experiments/sim2real && python3 -m unittest test_panel
```

## OpenMV H7 Plus

OpenMV 尚未接入电脑。H7 Plus 可通过 USB 供电和通信，通常使用 Micro-USB 板端接口，电脑端为 Type-C 时需要 Type-C 转 Micro-USB 数据线。第一次读取不需要 microSD 卡，板载 Flash 可以运行脚本。OpenMV H7 Plus 官方资料说明其 USB 会呈现虚拟串口和 USB 存储，VIN/USB 输入范围为 3.6–5 V。不要同时接 LiPo 和 VIN/USB，也不要使用只能充电的数据线。

电脑环境已确认 Ubuntu 22.04.5、OpenCV 4.5.4、pyserial 3.5，当前用户已在 `dialout` 组。OpenMV IDE 尚未安装。接入后先执行：

```bash
lsusb
ls /dev/ttyACM* /dev/ttyUSB* 2>/dev/null
dmesg --follow
```

优先使用 OpenMV IDE 查看实时 framebuffer 和串口。OpenMV IDE 的 Ubuntu 22.04 64 位安装包来自[官方下载页](https://openmv.io/pages/download)。识别后再写 Python 读取脚本。OpenMV 摄像头不一定会作为 `/dev/video*` 出现，不能直接假定它是普通 UVC 摄像头。后续需要把 OpenMV 的颜色、AprilTag 或杯体位姿结果通过串口发给电脑，再接入 `cup_twin.py` 或 Z1 视觉控制器。

## 视觉和保温杯数字孪生

电脑内置摄像头已经用于仿真相机验证，但实际镜头固定、内参标定和相机到 Z1 基座的外参尚未完成。保温杯几何尺寸按直径 6 cm、高 14 cm 建模。纯绿色轮廓可以估计圆柱外接矩形，但无法可靠区分杯盖、杯底和绕自身轴旋转。推荐使用打印的 AprilTag 标记和固定基座参考标记。

```bash
python3 experiments/sim2real/calibrate_camera.py --corners 9 6 --square-mm 25 --out intrinsics.json photos/*.png
python3 experiments/sim2real/cup_twin.py --markers --debug --calibration intrinsics.json --poses trial.jsonl
```

## 重要文件

- [实机 viewer 说明](experiments/sim2real/README.md)
- [开放语言实验记录](experiments/contact/OPEN_LANGUAGE.md)
- [Z1 上电中文要点](experiments/sim2real/Z1-上电准备-中文要点.md)
- [离线 Z1 用户手册](experiments/sim2real/Unitree-Z1-用户手册.pdf)
- [本阶段总览](PROJECT_STATUS.md)

## 下一步

1. 标定 OpenMV 内参与畸变，独立测定光学台孔阵到基座的变换。检查腕部重投影、遮挡与多姿态定位。
2. 复核抓取证据、动态物体、推物和异常停止，再评估实体执行条件。保留原始编码器值。
3. 统一初态、数据和评分后，再做其他算法的 Z1 基线。分阶段验收见[规划](规划.md)。
