"""Export the original OpenMV sequence, without a viewer or a robot connection."""
import argparse
import json
import math
from pathlib import Path
import subprocess
import tempfile

import imageio_ffmpeg


LOGS = Path(__file__).resolve().parent/"logs"


def export(directory, output=None):
    directory = Path(directory).resolve()
    meta = json.loads((directory/"summary.json").read_text())
    rows = []
    with (directory/"frames.jsonl").open() as stream:
        for line in stream:
            row = json.loads(line)
            name = row["file"]
            t = float(row["t"])
            if (name != f"{int(row['index']):06d}.png" or not (directory/name).is_file()
                    or not math.isfinite(t) or (rows and t<=rows[-1][0])):
                raise ValueError(f"帧名或时间戳无效 {name}")
            rows.append((t,name))
    if len(rows)<2 or len(rows)!=meta["saved"]:
        raise ValueError("原始帧不完整或片段太短")
    output = Path(output).resolve() if output else directory.with_suffix(".camera.mp4")
    if output.exists():
        raise FileExistsError(output)
    # Use actual image arrival times. A slower camera leaves longer intervals
    # between frames. No fabricated intermediate poses or nominal capture FPS.
    with tempfile.NamedTemporaryFile(mode="w",dir=directory,suffix=".ffconcat") as file:
        file.write("ffconcat version 1.0\n")
        for i,(stamp,name) in enumerate(rows):
            file.write(f"file '{name}'\noption framerate 1000\n")
            if i+1<len(rows):
                file.write(f"duration {rows[i+1][0]-stamp:.6f}\n")
        file.flush()
        with tempfile.TemporaryDirectory(dir=output.parent) as temp:
            target = Path(temp)/"camera.mp4"
            subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(),"-v","error","-nostdin","-xerror",
                            "-f","concat","-safe","0","-i",file.name,"-an","-c:v","libx264",
                            "-crf","17","-pix_fmt","yuv420p","-threads","2","-fps_mode","vfr",
                            "-video_track_timescale","1000","-movflags","+faststart",str(target)],
                           check=True)
            output.hardlink_to(target)
    return output,len(rows),rows[-1][0]-rows[0][0],meta.get("dropped",0)


def main():
    parser = argparse.ArgumentParser(description="将已结束的实物录像导出为无字幕 OpenMV 视频。")
    parser.add_argument("directory",type=Path,nargs="?",help="对应的 .frames 目录，默认最近完成的一次")
    parser.add_argument("--out",type=Path)
    args = parser.parse_args()
    directory = args.directory
    if directory is None:
        latest = max(LOGS.glob("real-*.frames"),key=lambda f:f.stat().st_mtime,default=None)
        if latest is None or not (latest/"summary.json").is_file():
            parser.error("尚未有完整录像，请先点击「结束录像」并等待保存")
        directory = latest
    try:
        output,count,seconds,drops = export(directory,args.out)
    except FileExistsError:
        parser.error("文件已存在，请用 --out 指定另一个文件名")
    except (OSError,ValueError,KeyError,subprocess.CalledProcessError) as exc:
        parser.error(str(exc))
    print(f"{output}  ·  {count} 帧  ·  {seconds:.2f} 秒  ·  采集写盘丢帧 {drops}")


if __name__=="__main__":
    main()
