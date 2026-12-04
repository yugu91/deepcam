"""DeepCam Avatar — drive a photo with your webcam (LivePortrait) for TikTok LIVE.

Live (webcam -> preview + OBS virtual camera):
    python live_avatar.py --avatar assets/prepared/default/manifest.json --camera 0 --vcam --preview

Live with a new background, pushed to MediaMTX / any RTMP server:
    python live_avatar.py --avatar ... --bg assets/bg/studio.jpg --rtmp rtmp://127.0.0.1:1935/avatar

Offline test (drive with a recorded clip, keep its audio):
    python live_avatar.py --avatar ... --driving me_talking.mp4 --out out.mp4

Preview window keys:  q quit | c recalibrate neutral pose | b toggle background | +/- head gain
Look straight at the camera with your mouth closed when it starts (that frame is the neutral pose).
"""
from __future__ import annotations

import argparse
import threading
import time
from pathlib import Path
from typing import Optional

import cv2
import numpy as np

import lp_bridge  # sets MPS fallback + LivePortrait path before torch-heavy imports
from engine import AvatarEngine, Settings
from sinks import FFmpegSink, PreviewSink, VirtualCamSink


class LatestFrameCamera:
    """Reads the webcam on a thread and always hands out the newest frame (never queues stale ones)."""

    def __init__(self, index: int, width: int, height: int, fps: int) -> None:
        self.cap = cv2.VideoCapture(index, cv2.CAP_AVFOUNDATION)
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        self.cap.set(cv2.CAP_PROP_FPS, fps)
        if not self.cap.isOpened():
            raise SystemExit(f"Cannot open camera {index} (grant Camera permission to your terminal app).")
        self.frame: Optional[np.ndarray] = None
        self.seq = 0
        self.running = True
        self.cond = threading.Condition()
        threading.Thread(target=self._loop, daemon=True).start()

    def _loop(self) -> None:
        while self.running:
            ok, f = self.cap.read()
            if not ok:
                time.sleep(0.01)
                continue
            with self.cond:
                self.frame, self.seq = f, self.seq + 1
                self.cond.notify_all()

    def read(self, last_seq: int) -> tuple[np.ndarray, int]:
        with self.cond:
            self.cond.wait_for(lambda: self.seq != last_seq, timeout=1.0)
            return self.frame, self.seq

    def close(self) -> None:
        self.running = False
        self.cap.release()


def debug_view(img: np.ndarray, engine: AvatarEngine) -> np.ndarray:
    """Avatar frame with the driving crop (what LivePortrait actually sees) and pose numbers burned in."""
    out = img.copy()
    crop = engine.last_driving_crop
    if crop is not None:
        k = out.shape[1] // 3
        out[40 : 40 + k, :k] = cv2.resize(crop, (k, k))
    if engine.last_pose is not None:
        p = engine.last_pose
        txt = f"dP {p[0]:+.0f} dY {p[1]:+.0f} dR {p[2]:+.0f} s {p[5]:.2f} rel {engine.reliability:.2f}"
        cv2.putText(out, txt, (10, out.shape[0] - 20), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (255, 0, 0), 3)
    return out


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--avatar", default="assets/prepared/default/manifest.json", help="manifest.json from prepare_avatar.py")
    src = ap.add_mutually_exclusive_group()
    src.add_argument("--camera", type=int, default=0, help="webcam index")
    src.add_argument("--driving", help="driving video file (offline mode)")
    ap.add_argument("--cam-size", default="1280x720")
    ap.add_argument("--mirror", action="store_true", help="flip the webcam horizontally before driving")
    ap.add_argument("--fps", type=int, default=25, help="output frame rate")
    # outputs
    ap.add_argument("--preview", action="store_true")
    ap.add_argument("--vcam", action="store_true", help="send to OBS Virtual Camera")
    ap.add_argument("--rtmp", help="push url: rtmp://..., rtsp://..., srt://...")
    ap.add_argument("--out", help="write an mp4 file")
    ap.add_argument("--bitrate", default="6M")
    # look
    ap.add_argument("--bg", help="background: image / video path or '#00ff00'. Omit to keep the photo background")
    ap.add_argument("--matte-downsample", type=float, default=0.5)
    # motion
    ap.add_argument("--pose-gain", type=float, default=1.0)
    ap.add_argument("--exp-gain", type=float, default=1.0)
    ap.add_argument("--max-yaw", type=float, default=None, help="deg; default 25 for one photo, auto for multi-angle")
    ap.add_argument("--max-pitch", type=float, default=25.0)
    ap.add_argument("--max-roll", type=float, default=25.0)
    ap.add_argument("--no-translate", action="store_true", help="ignore head translation / distance changes")
    ap.add_argument("--fade-ms", type=float, default=200.0)
    ap.add_argument("--cpu", action="store_true", help="force CPU (debug)")
    ap.add_argument("--fp32", action="store_true", help="disable fp16 warping/decoder on MPS (slower, for comparison)")
    ap.add_argument("--debug", action="store_true", help="preview shows the driving face crop + pose numbers")
    ap.add_argument("--save-driving", help="also record the raw webcam frames to this mp4 (for offline repro)")
    return ap.parse_args()


def main() -> None:
    args = parse_args()
    print("[1/3] loading LivePortrait ...")
    wrapper, cropper, inf_cfg, crop_cfg = lp_bridge.build_models(force_cpu=args.cpu, half=not args.fp32)
    print(f"  device: {wrapper.device}")
    settings = Settings(
        pose_gain=args.pose_gain, exp_gain=args.exp_gain, max_yaw=args.max_yaw,
        max_pitch=args.max_pitch, max_roll=args.max_roll, translate=not args.no_translate, fade_ms=args.fade_ms,
    )
    engine = AvatarEngine(wrapper, cropper, inf_cfg, crop_cfg, settings)

    print("[2/3] loading avatar sources ...")
    engine.load_manifest(args.avatar)
    W, H = engine.size

    compositor = None
    if args.bg:
        from compositor import Background, Compositor

        compositor = Compositor(engine, Background(args.bg, (W, H)), wrapper.device, args.matte_downsample)
    use_bg = compositor is not None

    print("[3/3] starting outputs ...")
    sinks = []
    preview = PreviewSink() if args.preview else None
    if preview:
        sinks.append(preview)
    if args.vcam:
        sinks.append(VirtualCamSink(W, H, args.fps))
    if args.rtmp:
        sinks.append(FFmpegSink(args.rtmp, W, H, args.fps, args.bitrate))
    if args.out:
        sinks.append(FFmpegSink(args.out, W, H, args.fps, args.bitrate, audio_from=args.driving))
    if not sinks:
        raise SystemExit("No output selected: add --preview, --vcam, --rtmp or --out")

    cam, video = None, None
    if args.driving:
        video = cv2.VideoCapture(args.driving)
        if not video.isOpened():
            raise SystemExit(f"Cannot open {args.driving}")
    else:
        cw, ch = (int(v) for v in args.cam_size.split("x"))
        cam = LatestFrameCamera(args.camera, cw, ch, 30)

    raw_sink = None

    print("running. Look straight at the camera, mouth closed (neutral pose). q = quit, c = recalibrate")
    seq, n, t_report = 0, 0, time.perf_counter()
    acc = {"track_ms": 0.0, "render_ms": 0.0, "matte_ms": 0.0}
    try:
        while True:
            if video is not None:
                ok, frame = video.read()
                if not ok:
                    break
            else:
                frame, seq = cam.read(seq)
                if frame is None:
                    continue
            if args.mirror:
                frame = cv2.flip(frame, 1)
            if args.save_driving and cam is not None:
                if raw_sink is None:
                    fh, fw = frame.shape[:2]
                    raw_sink = FFmpegSink(args.save_driving, fw, fh, 30, "8M")
                    print(f"  recording webcam {fw}x{fh} -> {args.save_driving}")
                raw_sink.write(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))

            res = engine.process(frame)
            img = res.image_rgb
            if use_bg:
                t = time.perf_counter()
                img = compositor(img, engine.weights)
                acc["matte_ms"] += (time.perf_counter() - t) * 1e3
            for k in ("track_ms", "render_ms"):
                acc[k] += res.timings.get(k, 0.0)

            n += 1
            now = time.perf_counter()
            overlay = f"{res.source_label} yaw {res.yaw:+.0f}" + ("" if res.tracked else "  NO FACE")
            for s in sinks:
                if s is preview and args.debug:
                    s.write(debug_view(img, engine), overlay)
                else:
                    s.write(img, overlay)

            if now - t_report >= 2.0:
                fps = n / (now - t_report)
                print(f"  {fps:5.1f} fps | track {acc['track_ms']/n:5.1f} ms | render {acc['render_ms']/n:5.1f} ms"
                      f" | matte {acc['matte_ms']/n:5.1f} ms | {overlay}")
                n, t_report = 0, now
                acc = dict.fromkeys(acc, 0.0)

            if preview:
                k = preview.key
                if k == ord("q"):
                    break
                if k == ord("c"):
                    engine.recalibrate()
                    print("  neutral pose reset")
                if k == ord("b") and compositor is not None:
                    use_bg = not use_bg
                if k in (ord("+"), ord("=")):
                    engine.s.pose_gain = round(engine.s.pose_gain + 0.1, 2)
                    print(f"  pose gain {engine.s.pose_gain}")
                if k == ord("-"):
                    engine.s.pose_gain = max(0.0, round(engine.s.pose_gain - 0.1, 2))
                    print(f"  pose gain {engine.s.pose_gain}")
    except KeyboardInterrupt:
        pass
    finally:
        for s in sinks:
            s.close()
        if raw_sink:
            raw_sink.close()
        if cam:
            cam.close()
        if video:
            video.release()


if __name__ == "__main__":
    main()
