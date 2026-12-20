"""Let a read-only observer finish and release the two devices before chat starts."""
from contextlib import contextmanager
import fcntl
from pathlib import Path
import time


def paths():
    directory = Path.home()/".cache"/"z1-board"
    directory.mkdir(mode=0o700, parents=True, exist_ok=True)
    return directory/"observer.lock", directory/"handoff"


@contextmanager
def observation_slot():
    path, request = paths()
    with path.open("a") as slot:
        try:
            fcntl.flock(slot, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise SystemExit("已有只读观察窗口，请在原窗口继续观察。") from None
        request.unlink(missing_ok=True)
        try:
            yield request
        finally:
            request.unlink(missing_ok=True)


def handoff_observer():
    path, request = paths()
    with path.open("a") as slot:
        deadline = time.monotonic()+10.
        while True:
            try:
                fcntl.flock(slot, fcntl.LOCK_EX | fcntl.LOCK_NB)
                return
            except BlockingIOError:
                if time.monotonic() >= deadline:
                    request.unlink(missing_ok=True)
                    raise SystemExit("只读窗口仍在退出，请等它完成保存再启动对话。")
                if not request.exists():
                    print("只读窗口正在保存记录，随后由对话窗口接管相机和编码器。", flush=True)
                    request.touch()
                time.sleep(.1)
