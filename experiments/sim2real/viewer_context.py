"""Manage the lifetime of MuJoCo's native passive viewer, independent of any robot link."""
from contextlib import contextmanager
import threading

import mujoco.viewer as native


@contextmanager
def native_viewer(model, data, **kwargs):
    """Close the native window before GLFW's interpreter-exit cleanup.

MuJoCo 3.6 launch_passive creates a daemon _launch_internal thread; Handle.close
only requests exit. Joining that thread avoids glfw.terminate racing render_loop.
No simulation state or vendor-private C++ object is accessed here.
"""
    before = set(threading.enumerate())
    handle = native.launch_passive(model, data, **kwargs)
    render_threads = [thread for thread in threading.enumerate()
                      if thread not in before and "_launch_internal" in thread.name]
    try:
        yield handle
    finally:
        handle.close()
        for thread in render_threads:
            thread.join(timeout=5.)
