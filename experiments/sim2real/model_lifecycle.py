"""Process ownership for the local Qwen chat worker on Linux."""
from contextlib import contextmanager
import ctypes
import fcntl
import multiprocessing as mp
import os
from pathlib import Path
import signal


def follow_parent():
    """Exit even when the GUI dies while CUDA loads or the request queue is idle."""
    parent = mp.parent_process()
    if parent is None:
        raise RuntimeError("模型必须由对话窗口启动")
    signal.signal(signal.SIGTERM, signal.SIG_DFL)
    libc = ctypes.CDLL(None, use_errno=True)
    pr_set_pdeathsig = 1
    if libc.prctl(pr_set_pdeathsig, signal.SIGTERM, 0, 0, 0) != 0:
        err = ctypes.get_errno()
        raise OSError(err, os.strerror(err))
    # The parent may have vanished between spawn and prctl.
    if os.getppid() != parent.pid:
        raise SystemExit(0)


@contextmanager
def model_slot(path=None):
    path = path or Path.home()/".cache"/"z1-board"/"qwen.lock"
    path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    with path.open("a+") as slot:
        try:
            fcntl.flock(slot, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            slot.seek(0)
            owner = slot.read().strip() or "未知"
            raise RuntimeError(f"另一个对话正在使用 Qwen（模型 PID {owner}），请先关闭原窗口。") from None
        slot.truncate(0)
        slot.write(str(os.getpid()))
        slot.flush()
        yield


def cuda_oom(exc):
    return "cuda out of memory" in str(exc).lower() or type(exc).__name__ == "OutOfMemoryError"


class ModelWorker:
    def __init__(self, target, *args):
        self.ctx = mp.get_context("spawn")
        self.target = target
        self.args = args
        self.process = None

    def start(self):
        self.close()
        # A terminated multiprocessing queue can contain an incomplete frame.
        self.requests = self.ctx.Queue(maxsize=2)
        self.responses = self.ctx.Queue()
        self.process = self.ctx.Process(target=self.target,
                                        args=(self.requests, self.responses, *self.args), daemon=True)
        self.process.start()

    def close(self):
        if self.process is None:
            return
        if self.process.pid is not None:
            if self.process.is_alive():
                self.process.terminate()
            self.process.join(timeout=2)
            if self.process.is_alive():
                self.process.kill()
                self.process.join(timeout=2)
        for queue in (self.requests, self.responses):
            queue.cancel_join_thread()
            queue.close()
        self.process.close()
        self.process = None
