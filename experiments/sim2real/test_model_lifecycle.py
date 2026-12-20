"""No GPU, serial hardware or physical motion required."""
import multiprocessing as mp
import os
from pathlib import Path
import struct
from tempfile import TemporaryDirectory
import time
import unittest
from unittest.mock import Mock

from model_lifecycle import ModelWorker, cuda_oom, follow_parent, model_slot
from openmv_camera import OpenMVCamera


def idle_model(requests, responses, path):
    follow_parent()
    with model_slot(path):
        responses.put("ready")
        requests.get(timeout=10)


def orphan_candidate(path, pipe):
    follow_parent()
    with model_slot(path):
        pipe.send("ready")
        time.sleep(10)


def crashed_window(path):
    ctx = mp.get_context("spawn")
    reader, writer = ctx.Pipe(duplex=False)
    child = ctx.Process(target=orphan_candidate, args=(path, writer))
    child.start()
    assert reader.poll(5) and reader.recv() == "ready"
    os._exit(0)


class TestModelLifecycle(unittest.TestCase):
    def test_abrupt_window_exit_releases_worker_lock(self):
        with TemporaryDirectory() as directory:
            path = Path(directory)/"slot"
            window = mp.get_context("spawn").Process(target=crashed_window, args=(path,))
            window.start()
            window.join(timeout=8)
            self.assertEqual(window.exitcode, 0)
            deadline = time.monotonic()+2
            while True:
                try:
                    with model_slot(path):
                        break
                except RuntimeError:
                    if time.monotonic() > deadline:
                        self.fail("orphan worker still holds the model lock")
                    time.sleep(.02)

    def test_exclusive_owner_and_fresh_reload_queues(self):
        with TemporaryDirectory() as directory:
            path = Path(directory)/"slot"
            worker = ModelWorker(idle_model, path)
            try:
                worker.start()
                self.assertEqual(worker.responses.get(timeout=5), "ready")
                with self.assertRaisesRegex(RuntimeError, str(worker.process.pid)):
                    with model_slot(path):
                        self.fail("second model acquired slot")
                worker.responses.put("old plan")
                worker.start()
                self.assertEqual(worker.responses.get(timeout=5), "ready")
            finally:
                worker.close()
            with model_slot(path):
                self.assertEqual(path.read_text(), str(os.getpid()))

    def test_oom_distinct_from_bad_plan(self):
        self.assertTrue(cuda_oom(RuntimeError("CUDA out of memory. Tried to allocate 24 MiB")))
        self.assertFalse(cuda_oom(ValueError("invalid task")))

    def test_usb_discards_partial_frame_before_firmware_query(self):
        camera = OpenMVCamera.__new__(OpenMVCamera)
        camera.port = Mock(timeout=3)
        camera.port.read.side_effect = [b"partial jpeg", b"", struct.pack("<III",4,6,0)]
        self.assertEqual(camera.version(), (4,6,0))
        self.assertEqual(camera.port.timeout, 3)
        camera.port.read.side_effect = [b"", b"\xff"*12]
        with self.assertRaises(ValueError):
            camera.version()
