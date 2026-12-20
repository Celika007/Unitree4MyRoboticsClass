"""Bridge MuJoCo's native Control sliders and Z1 joint feedback (radians)."""
import argparse
from math import degrees
from queue import Empty, SimpleQueue
import time

import glfw
import mujoco as mj

if __package__:
    from .viewer_context import native_viewer
    from .link import Link
    from .scene import build
else:
    from viewer_context import native_viewer
    from link import Link
    from scene import build


class JointBridge:
    def __init__(self, link=None, *, lab_layout=None, hardware_guard=False):
        self.model = build(lab_layout=lab_layout, hardware_guard=hardware_guard or
                           (link is not None and not link.demo))
        self.data = mj.MjData(self.model)
        self.link = link
        self.measured = None
        self.rejected = None
        self.mirror = False
        self.status = ""
        self.startup_check = None
        self.data.ctrl[:] = 0.0
        self.update()

    def update(self, keys=()):
        """Read the target from ctrl and write the displayed pose to qpos."""
        if self.link is not None:
            previous = self.measured
            self.measured, self.status, self.rejected = self.link.snapshot(include_rejected=True)
            if self.rejected is not None:
                self.mirror = True
                self.data.qpos[:] = self.rejected
                mj.mj_forward(self.model, self.data)
                return
            if self.measured is not None:
                if previous is None:
                    self.data.ctrl[:] = self.link.target_from_feedback(self.measured)
                    self.mirror = True
                    if not self.link.demo:
                        self.inspect_startup()
                for key in keys:
                    if key == glfw.KEY_ENTER and previous is not None:
                        self.link.apply(self.data.ctrl.copy())
                        self.mirror = True
                    elif key == glfw.KEY_M:
                        self.mirror = not self.mirror
                    elif key == glfw.KEY_H:
                        self.link.hold()
                        self.data.ctrl[:] = self.link.target_from_feedback(self.measured)
            elif self.mirror:
                # Freeze the last measured pose until fresh feedback arrives.
                return
        self.data.qpos[:] = self.measured if self.mirror else self.data.ctrl
        mj.mj_forward(self.model, self.data)

    def inspect_startup(self):
        """Use separate MjData. A first or reconnected sample must never set a goal."""
        if __package__:
            from .twin.commission import startup_report, startup_text
        else:
            from twin.commission import startup_report, startup_text
        try:
            self.startup_check = startup_report(self.model, self.measured)
            print(startup_text(self.startup_check), flush=True)
        except (OSError, ValueError) as exc:
            self.startup_check = dict(error=str(exc), hardware_commands=0, control_valid=False)
            print(f"首帧预检无结果，未回位。{exc}", flush=True)

    def wait_for_feedback(self, timeout=2.):
        """Populate the first rendered pose from encoders, including the gripper."""
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            self.update()
            if self.measured is not None or self.rejected is not None:
                return True
            time.sleep(.01)
        return False


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--real", action="store_true")
    group.add_argument("--demo", action="store_true")
    parser.add_argument("--lab-layout", type=str, help="measured layout JSON (visualization only)")
    args = parser.parse_args()
    bridge = JointBridge(lab_layout=args.lab_layout, hardware_guard=args.real)
    keys = SimpleQueue()
    if args.real or args.demo:
        bridge.link = Link(bridge.model.actuator_ctrlrange.copy(), demo=args.demo)
        bridge.link.start()
        if not bridge.wait_for_feedback(5.):
            bridge.link.done.set()
            bridge.link.join()
            raise SystemExit("没有收到有效Z1反馈，未打开零位模型。检查z1_ctrl/8072端口后重试。")
    with native_viewer(bridge.model, bridge.data, key_callback=keys.put,
                       show_right_ui=True) as viewer:
        with viewer.lock():
            viewer.cam.lookat[:] = [.13, 0, .24]
            viewer.cam.distance = 1.12
            viewer.cam.azimuth, viewer.cam.elevation = 113, -20
            if args.lab_layout:
                viewer.opt.geomgroup[4] = 1
                viewer.cam.lookat[:] = [.105,.025,.055]
                viewer.cam.distance = 1.66
                viewer.cam.azimuth, viewer.cam.elevation = -90,-36
        last_status = None
        try:
            while viewer.is_running():
                viewer.sync()
                pressed = []
                try:
                    while True:
                        pressed.append(keys.get_nowait())
                except Empty:
                    pass
                with viewer.lock():
                    try:
                        bridge.update(pressed)
                    except ValueError as exc:
                        print(exc, flush=True)
                if bridge.link is not None:
                    if bridge.status != last_status:
                        print(bridge.status, flush=True)
                        last_status = bridge.status
                    label = "Encoder pose" if bridge.mirror else "Target preview"
                    if args.demo:
                        label = "Demo | " + label
                    if bridge.rejected is not None:
                        limits = bridge.model.actuator_ctrlrange
                        values = [
                            f"{bridge.model.actuator(i).name} {degrees(q):+.2f} deg"
                            for i, q in enumerate(bridge.rejected)
                            if q < limits[i, 0] or q > limits[i, 1]
                        ]
                        viewer.set_texts((None, None, "Encoder | CONTROL LOCKED", ", ".join(values)))
                    elif bridge.measured is None:
                        label += " | NO FEEDBACK"
                    if bridge.rejected is None:
                        viewer.set_texts((None, None, label, "Enter: apply   M: switch view   H: hold"))
                time.sleep(.016)
        finally:
            if bridge.link is not None:
                bridge.link.done.set()
                bridge.link.join()


if __name__ == "__main__":
    main()
