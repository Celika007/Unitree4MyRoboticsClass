"""Read OpenMV USB debug frames and optionally ask the local Qwen vision model.

Protocol reference: openmv/openmv v4.4.3 tools/pyopenmv.py.
"""
import argparse
from pathlib import Path
import struct
import time

import cv2
import numpy as np
import serial


CAPTURE_SCRIPT = """import sensor, time
sensor.reset()
sensor.set_pixformat(sensor.RGB565)
sensor.set_framesize(sensor.QVGA)
sensor.skip_frames(time=1500)
while True:
    sensor.snapshot()
"""

CAPTURE_VGA_JPEG = """import sensor, time
sensor.reset()
sensor.set_pixformat(sensor.JPEG)
sensor.set_framesize(sensor.VGA)
sensor.set_quality(90)
sensor.skip_frames(time=1500)
while True:
    sensor.snapshot()
"""


class OpenMVCamera:
    def __init__(self, port):
        self.port = serial.Serial(port, 921600, timeout=3, write_timeout=3, exclusive=True)

    def command(self, code, length=0, payload=b""):
        self.port.write(struct.pack("<BBI", 0x30, code, length))
        if payload:
            self.port.write(payload)

    def read(self, length):
        data = self.port.read(length)
        if len(data) != length:
            raise TimeoutError(f"OpenMV USB expected {length} bytes, received {len(data)}")
        return data

    def version(self):
        # A previous reader can exit mid-JPEG. Drain the remaining USB payload
        # before issuing a request with a fixed 12-byte reply.
        timeout = self.port.timeout
        try:
            self.port.timeout = .08
            deadline = time.monotonic()+1.
            while self.port.read(16384):
                if time.monotonic() >= deadline:
                    raise TimeoutError("OpenMV USB 上一帧仍未读完")
        finally:
            self.port.timeout = timeout
        self.command(0x80, 12)
        version = struct.unpack("<III", self.read(12))
        if version[0] == 0 or max(version) > 255:
            raise ValueError("OpenMV 版本响应错位")
        return version

    def start(self, *, vga=False, jpeg=False):
        if jpeg and not vga:
            raise ValueError("JPEG 采集用于 VGA 跟踪")
        self.command(0x06)
        time.sleep(.1)
        self.command(0x0D, 4, struct.pack("<I", 1))
        if jpeg:
            script = CAPTURE_VGA_JPEG.encode()
        else:
            script = (CAPTURE_SCRIPT.replace("QVGA", "VGA") if vga else CAPTURE_SCRIPT).encode()
        self.command(0x05, len(script), script)

    def frame(self, timeout=10):
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            self.command(0x81, 12)
            width, height, kind = struct.unpack("<III", self.read(12))
            if not width:
                time.sleep(.01)
                continue
            length = width * height * kind if kind in (1, 2) else kind
            if not 0 < width <= 4096 or not 0 < height <= 4096 or not 0 < length <= 16*1024**2:
                raise ValueError(f"Invalid frame header {(width, height, kind)}")
            self.command(0x82, length)
            raw = self.read(length)
            if kind == 1:
                pixels = np.frombuffer(raw, np.uint8).reshape(height, width)
                return cv2.cvtColor(pixels, cv2.COLOR_GRAY2RGB)
            if kind == 2:
                pixels = np.frombuffer(raw, dtype=">u2").reshape(height, width).astype(np.uint32)
                return np.stack(((pixels >> 11)*255//31, ((pixels >> 5)&63)*255//63,
                                 (pixels&31)*255//31), axis=-1).astype(np.uint8)
            bgr = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
            if bgr is None or bgr.shape[:2] != (height, width):
                raise ValueError("OpenMV JPEG decode failed")
            return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        raise TimeoutError("No OpenMV frame. Run with --start to load the capture script into RAM.")

    def close(self):
        self.port.close()


def describe(rgb, question):
    import torch
    from PIL import Image
    from transformers import AutoProcessor, Qwen3VLForConditionalGeneration

    path = Path.home()/".cache/z1-models/Qwen3-VL-2B-Instruct"
    torch.set_num_threads(1)
    processor = AutoProcessor.from_pretrained(path, local_files_only=True)
    model = Qwen3VLForConditionalGeneration.from_pretrained(
        path, dtype=torch.bfloat16, local_files_only=True).to("cuda").eval()
    messages = [{"role": "user", "content": [
        {"type": "image", "image": Image.fromarray(rgb)},
        {"type": "text", "text": question}]}]
    batch = processor.apply_chat_template(messages, tokenize=True, add_generation_prompt=True,
                                          return_dict=True, return_tensors="pt").to("cuda")
    with torch.inference_mode():
        output = model.generate(**batch, max_new_tokens=180, do_sample=False,
                                temperature=None, top_p=None, top_k=None)
    print(processor.decode(output[0, batch.input_ids.shape[1]:], skip_special_tokens=True))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", default="/dev/ttyACM0")
    parser.add_argument("--start", action="store_true", help="run capture script in camera RAM")
    parser.add_argument("--preview", action="store_true", help="live image window, Q exits")
    parser.add_argument("--frames", type=int, default=20)
    parser.add_argument("--save", type=Path)
    parser.add_argument("--ask", help="send the last camera frame to local Qwen")
    args = parser.parse_args()
    if args.frames < 1:
        parser.error("--frames must be positive")
    camera = OpenMVCamera(args.port)
    try:
        print("OpenMV firmware", ".".join(map(str, camera.version())), flush=True)
        if args.start:
            camera.start()
        rgb = camera.frame()
        start = time.monotonic()
        count = 0
        while args.preview or count < args.frames:
            rgb = camera.frame()
            count += 1
            if args.preview:
                cv2.imshow("OpenMV USB camera", cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
                if cv2.waitKey(1) & 0xFF in (27, ord("q")):
                    break
        elapsed = time.monotonic() - start
        print(f"{rgb.shape[1]}x{rgb.shape[0]}, {count} frames, {count/elapsed:.2f} USB FPS", flush=True)
        if args.save:
            if not cv2.imwrite(str(args.save), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)):
                raise OSError(f"Cannot write {args.save}")
    finally:
        camera.close()
        cv2.destroyAllWindows()
    if args.ask:
        describe(rgb, args.ask)


if __name__ == "__main__":
    main()
