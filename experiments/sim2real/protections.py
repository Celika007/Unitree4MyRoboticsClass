"""Reversible engineering-protection switches for the real Z1 pickup flow.

Set any flag back to True to re-enable that gate. When False the corresponding
check is skipped ("commented out") so the verified-in-sim flow can run on the
real arm without being stopped by over-conservative limits.

These switches do NOT disable:
- joint speed/acceleration ramps and command clipping in link.py
- feedback freshness / communication timeout (0.2 s stale feedback still drops)
- the physical emergency stop / stop button / H key / /hold
"""

# 必须输入独立实测工位：关闭时直接用 OpenMV 估计作为执行工位
ENFORCE_SURVEYED_STATION = False

# J3 长时间不跟随、末端/关节跟踪偏差超限、段落超时时停止
ENFORCE_STALL_STOP = False

# 视觉/编码器配对失效、画面过期、观测丢失、随动证据不足时停止
ENFORCE_VISION_PAIRING = False

# 路径碰撞检查与关节限位检查
ENFORCE_COLLISION_AND_LIMITS = False

# 每个夹取阶段需要人工点击确认；关闭后规划完成自动连续执行下一段
REQUIRE_PHASE_CONFIRM = False
