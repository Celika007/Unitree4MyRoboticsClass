"""Record the existing OpenMV feed and encoder readout. No camera or robot connection."""
from functools import lru_cache
import json
from pathlib import Path
from queue import Empty, Full, Queue
from threading import Event, Thread

from PIL import Image, ImageDraw, ImageFont


SIZE = (1440, 864)
FPS = 10
WHITE, MUTED, MINT = "#f7fafb", "#b4c7d9", "#64ead4"


@lru_cache(maxsize=8)
def font(size):
    return ImageFont.truetype("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc", size, index=2)


def compose(rgb, angles, title, instruction, message, clock, evidence=""):
    """Keep camera pixels separate from captions and the signed J7 readout."""
    page = Image.new("RGB", SIZE, "#101c29")
    draw = ImageDraw.Draw(page)

    def text(x, y, caption, size=25, color=WHITE, anchor="lm"):
        draw.text((x,y), caption, font=font(size), fill=color, anchor=anchor)

    text(36,42,title,25,MINT)
    text(1398,42,clock,24,MUTED,"rm")
    text(36,104,instruction.replace("\n"," ")[:36],36)
    if evidence:
        text(1398,123,evidence,20,MINT,"rm")
    if rgb is None:
        text(420,460,"相机画面中断",28,MUTED)
    else:
        page.paste(Image.fromarray(rgb).resize((800,600), Image.Resampling.BILINEAR), (36,156))
    text(900,185,"关节编码器    /    °",25,MUTED)
    for i in range(7):
        y = 263 + 74*i
        draw.line((900,y-36,1398,y-36),fill="#324559")
        color = MINT if i == 6 else WHITE
        text(900,y,"J7   夹爪" if i == 6 else f"J{i+1}",26,color)
        text(1398,y,"—" if angles is None else f"{angles[i]:+.2f}°",33,color,"rm")
    line = message.replace("\n"," ")
    text(36,792,line[:53],24)
    text(36,830,line[53:106],24,MUTED)
    return page.tobytes()


def writer(path, fps=FPS):
    import imageio_ffmpeg
    return imageio_ffmpeg.write_frames(str(path), SIZE, fps=fps, codec="libx264",
        quality=8, output_params=["-threads","2","-preset","veryfast","-movflags","+faststart"])


class CameraArchive(Thread):
    """Store individual camera frames independently of the constant-rate presentation."""
    def __init__(self, path):
        super().__init__(name="openmv-archive", daemon=True)
        self.directory = Path(path).with_suffix(".frames")
        self.queue = Queue(maxsize=12)
        self.done = Event()
        self.error = None
        self.received = self.dropped = 0
        self.start()

    def offer(self, rgb, stamp, feedback, payload, instruction):
        if self.done.is_set() or self.error:
            return
        index = self.received
        self.received += 1
        row = dict(index=index, file=f"{index:06d}.png", t=stamp, instruction=instruction,
                   q=None, mode=None, age_ms=None, j7_tau_nm=None, j7_speed_rad_s=None,
                   payload=payload)
        if feedback:
            row.update(feedback)
        try:
            self.queue.put_nowait((rgb, row))
        except Full:
            self.dropped += 1

    def run(self):
        try:
            self.directory.mkdir(exist_ok=False)
            with (self.directory/"frames.jsonl").open("x", encoding="utf-8", buffering=1) as log:
                while not self.done.is_set() or not self.queue.empty():
                    try:
                        rgb, row = self.queue.get(timeout=.1)
                    except Empty:
                        continue
                    Image.fromarray(rgb).save(self.directory/row["file"], compress_level=1)
                    log.write(json.dumps(row, ensure_ascii=False, allow_nan=False)+"\n")
            meta = dict(received=self.received, dropped=self.dropped,
                        saved=self.received-self.dropped, clock="host_monotonic_s")
            (self.directory/"summary.json").write_text(json.dumps(meta), encoding="utf-8")
            if not meta["saved"]:
                self.error = "未收到相机帧"
            elif self.dropped:
                self.error = f"写盘队列满，丢失 {self.dropped} 帧"
        except Exception as exc:
            self.error = str(exc) or type(exc).__name__


class DemoVideo(Thread):
    """Lossy queue so a slow encoder cannot stall motion or camera feedback."""
    def __init__(self, path):
        super().__init__(name="z1-video", daemon=True)
        self.path = path
        self.queue = Queue(maxsize=2)
        self.done = Event()
        self.error = None
        self.first = None
        self.index = -1
        self.archive = CameraArchive(path)
        self.start()

    def offer(self, now, rgb, angles, title, instruction, message, evidence=""):
        if self.first is None:
            self.first = now
        index = int((now - self.first)*FPS)
        if index <= self.index or self.error:
            return
        try:
            self.queue.put_nowait((index, rgb, angles, title, instruction, message, evidence))
            self.index = index
        except Full:
            pass

    def run(self):
        try:
            video = writer(self.path)
            video.send(None)
            try:
                written = 0
                previous = None
                while not self.done.is_set() or not self.queue.empty():
                    try:
                        index, rgb, angles, title, instruction, message, evidence = self.queue.get(timeout=.1)
                    except Empty:
                        continue
                    while written < index:
                        video.send(previous)
                        written += 1
                    previous = compose(rgb,angles,title,instruction,message,f"{index/FPS:.1f} s",evidence)
                    video.send(previous)
                    written += 1
            finally:
                video.close()
        except Exception as exc:
            self.error = str(exc) or type(exc).__name__
        finally:
            self.archive.done.set()
            self.archive.join()
            if self.archive.error:
                self.error = (self.error or "") + f" 原始帧存档异常，{self.archive.error}"

    def close(self):
        self.done.set()
        self.join(timeout=10)
        if self.is_alive():
            self.error = "视频编码尚未完成"
