"""Output sinks for avatar frames (all take RGB uint8 frames of a fixed size)."""
from __future__ import annotations

import shutil
import subprocess
from typing import Optional

import cv2
import numpy as np


class PreviewSink:
    """Local preview window (scaled down). Returns the last key pressed via .key."""

    def __init__(self, title: str = "DeepCam Avatar", max_h: int = 900) -> None:
        self.title, self.max_h, self.key = title, max_h, -1

    def write(self, rgb: np.ndarray, overlay: Optional[str] = None) -> None:
        bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        h, w = bgr.shape[:2]
        if h > self.max_h:
            bgr = cv2.resize(bgr, (int(w * self.max_h / h), self.max_h), interpolation=cv2.INTER_AREA)
        if overlay:
            cv2.putText(bgr, overlay, (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
        cv2.imshow(self.title, bgr)
        self.key = cv2.waitKey(1) & 0xFF

    def close(self) -> None:
        cv2.destroyWindow(self.title)


class VirtualCamSink:
    """OBS Virtual Camera via pyvirtualcam (install OBS and start its virtual camera once)."""

    def __init__(self, width: int, height: int, fps: int) -> None:
        import pyvirtualcam

        self.cam = pyvirtualcam.Camera(width=width, height=height, fps=fps, fmt=pyvirtualcam.PixelFormat.RGB)
        print(f"  virtual camera: {self.cam.device}")

    def write(self, rgb: np.ndarray, overlay: Optional[str] = None) -> None:
        self.cam.send(rgb)

    def close(self) -> None:
        self.cam.close()


class FFmpegSink:
    """Pipe raw frames into ffmpeg: RTMP/RTSP/SRT push (VideoToolbox H.264) or an mp4 file.

    `audio_from` muxes the audio track of another file (offline test: keep the driving clip's voice).
    """

    def __init__(self, url: str, width: int, height: int, fps: int, bitrate: str = "6M",
                 audio_from: Optional[str] = None) -> None:
        if not shutil.which("ffmpeg"):
            raise SystemExit("ffmpeg not found: brew install ffmpeg")
        cmd = ["ffmpeg", "-loglevel", "error", "-y",
               "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{width}x{height}", "-r", str(fps), "-i", "-"]
        if audio_from:
            cmd += ["-i", audio_from, "-map", "0:v", "-map", "1:a?", "-c:a", "aac", "-shortest"]
        cmd += ["-c:v", "h264_videotoolbox", "-b:v", bitrate, "-pix_fmt", "yuv420p", "-g", str(fps * 2)]
        if url.startswith("rtmp://"):
            cmd += ["-realtime", "1", "-f", "flv", url]
        elif url.startswith("rtsp://"):
            cmd += ["-realtime", "1", "-f", "rtsp", "-rtsp_transport", "tcp", url]
        elif url.startswith("srt://"):
            cmd += ["-realtime", "1", "-f", "mpegts", url]
        else:
            cmd += ["-movflags", "+faststart", url]
        self.proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
        self.url = url

    def write(self, rgb: np.ndarray, overlay: Optional[str] = None) -> None:
        try:
            self.proc.stdin.write(np.ascontiguousarray(rgb).tobytes())
        except BrokenPipeError:
            raise SystemExit(f"ffmpeg exited while writing to {self.url}")

    def close(self) -> None:
        if self.proc.stdin:
            self.proc.stdin.close()
        self.proc.wait(timeout=30)
