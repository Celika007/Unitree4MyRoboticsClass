"""Receive-only Linux observer. No actuator object, SDK calls or outgoing UDP packets."""
from collections import Counter, deque
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
import socket
import struct
import threading
import time

import cv2
import numpy as np

if "." in __package__:
    from ..board_access import observation_slot
    from ..link import read_state
    from ..openmv_camera import OpenMVCamera
else:
    from board_access import observation_slot
    from link import read_state
    from openmv_camera import OpenMVCamera


STAMPNS = getattr(socket,"SO_TIMESTAMPNS",35)
TIMESPEC = struct.Struct("@ll")
CONTROLLER = ("127.0.0.1",8071)
POSTURE = struct.Struct("<6d")


@dataclass(frozen=True)
class Sample:
    q: np.ndarray
    mode: int
    arrival_ns: int
    age_ms: float
    posture: object = None
    j7_tau_nm: object = None
    j7_speed_rad_s: object = None


class Feedback:
    """Drain datagrams at frame time. Kernel timestamps reject buffered old feedback."""
    def __init__(self, port=8072):
        self.socket = socket.socket(socket.AF_INET,socket.SOCK_DGRAM)
        self.counts = Counter()
        self.previous_ns = 0
        self.history = deque(maxlen=512)
        try:
            self.socket.setsockopt(socket.SOL_SOCKET,STAMPNS,1)
            self.socket.bind(("127.0.0.1",port))
            self.socket.setblocking(False)
        except OSError:
            self.socket.close()
            raise

    def close(self):
        self.socket.close()

    def drain(self):
        """Collect packets with kernel timestamps even when the camera blocks."""
        for _ in range(512):
            try:
                buf,ancillary,flags,peer = self.socket.recvmsg(1024,128)
            except BlockingIOError:
                break
            if peer!=CONTROLLER or flags & (socket.MSG_TRUNC|socket.MSG_CTRUNC):
                self.counts["wrong_source_or_truncated"]+=1
                continue
            for level,kind,payload in ancillary:
                if (level,kind)!=(socket.SOL_SOCKET,STAMPNS) or len(payload)<TIMESPEC.size:
                    continue
                sec,ns = TIMESPEC.unpack_from(payload)
                stamp = sec*10**9+ns
                if stamp<=self.previous_ns:
                    self.counts["outside_interval"]+=1
                    break
                self.previous_ns = stamp
                try:
                    q,mode,tau,speed = read_state(buf, telemetry=True)
                except ValueError:
                    self.counts["invalid"]+=1
                    self.history.append((stamp,None,None,None,None,None))
                    break
                self.counts["valid"]+=1
                pose = POSTURE.unpack_from(buf,len(buf)-POSTURE.size)
                self.history.append((stamp,q,mode,pose if np.isfinite(pose).all() else None,tau,speed))
                break

    def nearest(self, capture_ns, *, max_skew_ms=55.):
        """Pair a buffered image with the nearest real measurement. Never interpolate."""
        if self.history:
            stamp,q,mode,pose,tau,speed = min(self.history,key=lambda e:abs(e[0]-capture_ns))
            age = (capture_ns-stamp)*1.e-6
            if q is not None and abs(age)<=max_skew_ms:
                return Sample(q,mode,stamp,age,pose,tau,speed)
        self.counts["missing_pair"]+=1
        return None


@contextmanager
def stream(port="/dev/ttyACM0", *, restart=False, camera_only=False, reuse_only=False):
    """Reuse existing VGA stream if possible. Only the RAM capture script is started."""
    if restart and reuse_only:
        raise ValueError("不能同时重启相机和只读现有图像流")
    with observation_slot() as handoff:
        feedback = None if camera_only else Feedback()
        camera = None
        try:
            camera = OpenMVCamera(port)
            version = camera.version()
            started = False
            if not restart:
                try:
                    first = camera.frame(timeout=.65)
                except TimeoutError as exc:
                    if reuse_only or not str(exc).startswith("No OpenMV frame"):
                        raise
                    restart = True
            if restart:
                camera.start(vga=True, jpeg=True)
                first = camera.frame()
                started = True
            if first.shape != (480,640,3):
                raise ValueError("需要 640×480 图像，请确认当前脚本可被替换后使用 --restart-camera")
            meta = dict(firmware=version,ram_script_started=started,resolution_wh=[640,480],
                        rotation_deg=180,hardware_commands=0,calibrated=False,
                        synchronization="nearest kernel UDP timestamp to host image receipt; one-frame delay",
                        max_skew_ms=55.,exposure_synchronized=False)

            def frames():
                previous = None
                while not handoff.exists():
                    t0 = time.monotonic()
                    frame = camera.frame(timeout=2)
                    wall = time.time_ns()
                    t1 = time.monotonic()
                    if frame.shape!=first.shape:
                        raise ValueError("采图分辨率发生改变")
                    current = (cv2.rotate(frame,cv2.ROTATE_180),wall,t1,(t1-t0)*1000)
                    if feedback is not None:
                        feedback.drain()
                    ready,previous = previous,current
                    if ready is None:
                        continue
                    rgb,stamp,mono,read_ms = ready
                    sample = None if feedback is None else feedback.nearest(stamp)
                    if feedback is not None:
                        meta["datagrams"] = dict(feedback.counts)
                    row = dict(wall_ns=stamp,t=mono,read_ms=read_ms,mode=None,q=None,age_ms=None)
                    if sample is not None:
                        row.update(q=sample.q.tolist(),mode=sample.mode,age_ms=sample.age_ms,
                                   arrival_ns=sample.arrival_ns,posture=sample.posture,
                                   j7_tau_nm=sample.j7_tau_nm,j7_speed_rad_s=sample.j7_speed_rad_s)
                    yield rgb,row
            yield frames(),meta
        finally:
            if feedback is not None:
                feedback.close()
            if camera is not None:
                camera.close()


def logged(frames, meta, directory):
    """Tee a finite run to local PNGs. Never replace a previous recording."""
    from .evaluate import save
    directory = Path(directory)
    directory.mkdir(parents=True,exist_ok=False)
    rows = []
    try:
        for i,(rgb,row) in enumerate(frames):
            row = dict(row,index=i,file=f"{i:04d}.png")
            if not cv2.imwrite(str(directory/row["file"]),rgb[:,:,::-1]):
                raise OSError("保存相机记录失败")
            rows.append(row)
            yield rgb,row
    finally:
        summarize(meta,rows)
        save(directory/"frames.json",dict(meta=meta,rows=rows))


def summarize(meta, rows):
    from .evaluate import stats
    pairs = [r for r in rows if r["q"] is not None]
    meta.update(frames=len(rows),paired=len(pairs),modes=dict(Counter(r["mode"] for r in pairs)),
                fps=(len(rows)-1)/(rows[-1]["t"]-rows[0]["t"]) if len(rows)>1 else 0.,
                abs_skew_ms=stats([abs(r["age_ms"]) for r in pairs]),read_ms=stats([r["read_ms"] for r in rows]))
    if pairs:
        qdeg = np.rad2deg([r["q"] for r in pairs])
        meta.update(first_deg=qdeg[0],range_deg=np.ptp(qdeg,axis=0))
    return meta


def capture(directory, count, **options):
    """Save local synchronized observations, with no command channel."""
    from itertools import islice
    if count<2:
        raise ValueError("采集需要至少两帧")
    with stream(**options) as (frames,meta):
        for _ in logged(islice(frames,count),meta,directory):
            pass
    if meta["frames"]<2:
        raise RuntimeError("观察被打断")
    return meta


@contextmanager
def latest(frames, meta):
    """Decouple the camera clock from rendering. A slow consumer never builds a backlog."""
    ready = threading.Condition()
    pending = deque(maxlen=1)
    done = threading.Event()
    errors = []
    meta["superseded"] = 0

    def pump():
        try:
            try:
                for item in frames:
                    with ready:
                        if done.is_set():
                            return
                        meta["superseded"] += int(bool(pending))
                        pending.append(item)
                        ready.notify()
            finally:
                # Finalize the PNG manifest on the thread owning the generator,
                # including an early window close while waiting for a USB read.
                close = getattr(frames,"close",None)
                if close is not None:
                    close()
        except Exception as exc:
            errors.append(exc)
        finally:
            with ready:
                done.set()
                ready.notify()

    def consume():
        while True:
            with ready:
                ready.wait_for(lambda:pending or done.is_set())
                if errors:
                    raise errors[0]
                if not pending:
                    return
                item = pending.popleft()
            yield item

    reader = threading.Thread(target=pump,name="OpenMV passive reader",daemon=True)
    reader.start()
    try:
        yield consume()
    finally:
        done.set()
        reader.join(timeout=5.)
