import argparse
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Optional

import numpy as np
import pyvirtualcam

CREATE_NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)


def find_ffmpeg() -> Optional[str]:
    """优先使用客户端目录自带的 ffmpeg（ffmpeg/ffmpeg.exe），找不到再查系统 PATH。"""
    if getattr(sys, "frozen", False):  # PyInstaller 打包后
        base = Path(sys.executable).resolve().parent
    else:
        base = Path(__file__).resolve().parent
    for cand in (base / "ffmpeg" / "ffmpeg.exe", base / "ffmpeg.exe", base / "ffmpeg" / "ffmpeg", base / "ffmpeg" / "bin" / "ffmpeg.exe"):
        if cand.is_file():
            return str(cand)
    return shutil.which("ffmpeg")


FFMPEG_BIN = find_ffmpeg()


def read_exact(stream, num_bytes: int):
    buf = bytearray()
    while len(buf) < num_bytes:
        chunk = stream.read(num_bytes - len(buf))
        if not chunk:
            return None
        buf.extend(chunk)
    return bytes(buf)


def main():
    parser = argparse.ArgumentParser(description="Pull OBS/RTSP/SRT stream to Windows Virtual Camera")
    parser.add_argument(
        "url",
        nargs="?",
        default="rtsp://192.168.0.3:8554/out",
        help="Stream URL (default: rtsp://192.168.0.3:8554/out)",
    )
    parser.add_argument("--width", type=int, default=640, help="Virtual camera width (default: 640)")
    parser.add_argument("--height", type=int, default=480, help="Virtual camera height (default: 480)")
    parser.add_argument("--fps", type=int, default=30, help="Virtual camera FPS (default: 30)")
    args = parser.parse_args()

    if not FFMPEG_BIN:
        sys.exit("未找到 ffmpeg，请确认客户端目录下存在 ffmpeg\\ffmpeg.exe。")

    frame_bytes = args.width * args.height * 3

    with pyvirtualcam.Camera(
        width=args.width,
        height=args.height,
        fps=args.fps,
        fmt=pyvirtualcam.PixelFormat.BGR,
    ) as cam:
        print(f"虚拟摄像头已就绪: {cam.device} ({args.width}x{args.height} @ {args.fps}fps)")
        print(f"正在拉取流: {args.url} (按 Ctrl+C 退出)")

        while True:
            cmd = [
                FFMPEG_BIN,
                "-hide_banner",
                "-loglevel",
                "warning",
                "-fflags",
                "nobuffer",
                "-flags",
                "low_delay",
                "-probesize",
                "32768",
                "-analyzeduration",
                "500000",
            ]
            if args.url.lower().startswith("rtsp://"):
                cmd += ["-rtsp_transport", "tcp"]
            cmd += [
                "-i",
                args.url,
                "-vf",
                f"scale={args.width}:{args.height}",
                "-f",
                "rawvideo",
                "-pix_fmt",
                "bgr24",
                "-",
            ]

            proc = subprocess.Popen(
                cmd,
                stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL,
                bufsize=0,
                creationflags=CREATE_NO_WINDOW,
            )
            try:
                while True:
                    raw = read_exact(proc.stdout, frame_bytes)
                    if raw is None:
                        break
                    frame = np.frombuffer(raw, dtype=np.uint8).reshape((args.height, args.width, 3))
                    cam.send(frame)
            except KeyboardInterrupt:
                proc.terminate()
                break
            finally:
                if proc.poll() is None:
                    proc.terminate()
                    try:
                        proc.wait(timeout=2)
                    except subprocess.TimeoutExpired:
                        proc.kill()

            print("流已断开，1 秒后自动重连...")
            time.sleep(1.0)


if __name__ == "__main__":
    main()
