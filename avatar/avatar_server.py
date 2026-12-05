"""DeepCam Avatar API — run the digital human on the Mac Studio, drive it from a remote client.

The client (windows_client/face_swap_client.py, Windows or Mac) talks the same protocol as the
old face-swap server:

    client webcam --ffmpeg RTSP push--> MediaMTX :8554/in
        --> this process (LivePortrait avatar) --> MediaMTX :8554/out
        --> client virtual camera / OBS (RTSP / RTMP / SRT pull)

Endpoints: /api/health  /api/face (one photo, or several angles)   /api/settings  /api/start  /api/stop  /api/status  /api/recalibrate

    cd avatar && .venv/bin/python -m uvicorn avatar_server:app --host 0.0.0.0 --port 8000
    (or as a launchd service, see service.sh: ./service.sh install)
"""
from __future__ import annotations

import json
import os
import re
import shutil
import socket
import subprocess
import threading
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Optional

import cv2
import numpy as np

import lp_bridge  # path + MPS setup before torch-heavy imports
from engine import AvatarEngine, Settings
from prepare_avatar import bust_rect

from fastapi import FastAPI, File, HTTPException, Request, UploadFile
from fastapi.concurrency import run_in_threadpool
from pydantic import BaseModel, Field

AVATAR_DIR = Path(__file__).resolve().parent
UPLOAD_DIR = AVATAR_DIR / "assets" / "uploads"
MAX_ANGLES = 7
DEFAULT_MANIFEST = Path(os.environ.get("AVATAR_MANIFEST", AVATAR_DIR / "assets/prepared/default/manifest.json"))
RTSP_PORT = int(os.environ.get("DEEPCAM_RTSP_PORT", "8554"))
RTMP_PORT = int(os.environ.get("DEEPCAM_RTMP_PORT", "1935"))
SRT_PORT = int(os.environ.get("DEEPCAM_SRT_PORT", "8890"))
PUBLIC_HOST = os.environ.get("DEEPCAM_PUBLIC_HOST", "192.168.0.2")
FFMPEG = os.environ.get("FFMPEG_BIN", "/opt/homebrew/bin/ffmpeg" if Path("/opt/homebrew/bin/ffmpeg").exists() else "ffmpeg")
# The avatar photo is rendered at 1080x1920; stream a lighter 9:16 frame over the LAN.
OUT_W = int(os.environ.get("AVATAR_OUT_W", "720"))
OUT_H = int(os.environ.get("AVATAR_OUT_H", "1280"))


def stream_urls(host: str) -> dict:
    return {
        "ingest_rtsp": f"rtsp://{host}:{RTSP_PORT}/in",
        "obs_rtsp": f"rtsp://{host}:{RTSP_PORT}/out",
        "obs_rtmp": f"rtmp://{host}:{RTMP_PORT}/out",
        "obs_srt": f"srt://{host}:{SRT_PORT}?streamid=read:out",
    }


def kill(proc: Optional[subprocess.Popen]) -> None:
    if proc is None or proc.poll() is not None:
        return
    proc.terminate()
    try:
        proc.wait(timeout=2)
    except subprocess.TimeoutExpired:
        proc.kill()


def count_similar_faces(cropper, bgr: np.ndarray, ratio: float = 0.5) -> int:
    """Faces at least `ratio` as wide as the largest one. 2+ means a collage (e.g. front/left/right
    side by side in one image), which must be split into separate photos. Small background faces don't count."""
    faces = cropper.face_analysis_wrapper.get(bgr, flag_do_landmark_2d_106=False, direction="large-small")
    widths = [float(f.bbox[2] - f.bbox[0]) for f in faces]
    if not widths:
        return 0
    biggest = max(widths)
    return sum(w >= biggest * ratio for w in widths)


# ----------------------------------------------------------------------------- runtime
class AvatarService:
    """Owns the LivePortrait engine and the RTSP in -> avatar -> RTSP out loop."""

    def __init__(self) -> None:
        print("[avatar-server] loading LivePortrait ...", flush=True)
        self.wrapper, self.cropper, inf_cfg, self.crop_cfg = lp_bridge.build_models()
        self.engine = AvatarEngine(self.wrapper, self.cropper, inf_cfg, self.crop_cfg, Settings(),
                                  render_size=(OUT_W, OUT_H))
        self.lock = threading.Lock()          # one user of the engine (and the GPU) at a time
        self.face_name: Optional[str] = None
        self.mirror = False
        self.state = "idle"
        self.error: Optional[str] = None
        self.fps = 0.0
        self.timings = {"track_ms": 0.0, "render_ms": 0.0}
        self.input_fps = 0.0
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._procs: list[subprocess.Popen] = []
        if DEFAULT_MANIFEST.exists():
            with self.lock:
                self.engine.load_manifest(DEFAULT_MANIFEST)
            self.face_name = DEFAULT_MANIFEST.parent.name
        print(f"[avatar-server] ready on {self.wrapper.device}, avatar = {self.face_name}", flush=True)

    # ------------------------------------------------------------------ avatar photo
    def set_faces(self, items: list[tuple[bytes, str]]) -> dict:
        """Build the avatar from one photo, or several angles of the same person (front + sides).

        The most frontal photo (smallest measured yaw) defines the 9:16 crop and every other angle is
        cut with that same rectangle, so the body stays put when the engine switches between them
        (same rule as prepare_avatar.py). The result is also saved under assets/uploads/<name>/.
        """
        if not items:
            raise ValueError("没有收到图片")
        if len(items) > MAX_ANGLES:
            raise ValueError(f"最多上传 {MAX_ANGLES} 张角度照片")
        photos = []
        for data, filename in items:
            bgr = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
            if bgr is None:
                raise ValueError(f"无法解析图片 {filename}，请上传 jpg / png")
            photos.append((filename, bgr))

        warnings: list[str] = []
        ow, oh = 1080, 1920
        with self.lock:
            # Measure each photo's head yaw on the uncropped image to find the frontal one.
            yaws = []
            for filename, bgr in photos:
                n_big = count_similar_faces(self.cropper, bgr)
                if n_big >= 2:
                    raise ValueError(
                        f"{filename} 里有 {n_big} 张差不多大的人脸，看起来是几个角度拼在一起的图。"
                        "请把每个角度存成单独的图片，再在选择框里一次多选上传。"
                    )
                info = self.cropper.crop_source_image(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), self.crop_cfg)
                if info is None:
                    if len(photos) == 1:
                        raise ValueError("照片里没有检测到人脸，请换一张清晰的正脸照片")
                    warnings.append(f"{filename}: 没有检测到人脸，已跳过")
                    yaws.append(None)
                    continue
                kp = self.wrapper.get_kp_info(self.wrapper.prepare_source(info["img_crop_256x256"]))
                yaws.append(float(kp["yaw"].item()))
            usable = [i for i, y in enumerate(yaws) if y is not None]
            if not usable:
                raise ValueError("所有照片里都没有检测到人脸")
            front = min(usable, key=lambda i: abs(yaws[i]))
            if abs(yaws[front]) > 15:
                warnings.append(f"最正的一张 {photos[front][0]} 也偏了 {yaws[front]:+.0f}°，请加一张正脸照片")

            fbgr = photos[front][1]
            faces = self.cropper.face_analysis_wrapper.get(fbgr, flag_do_landmark_2d_106=True, direction="large-small")
            if not faces:
                raise ValueError(f"正脸照片 {photos[front][0]} 里没有检测到人脸")
            h, w = fbgr.shape[:2]
            left, top, cw, ch = bust_rect(faces[0].bbox[:4], w, h, 2.8, 0.30, ow / oh)
            interp = cv2.INTER_LANCZOS4 if cw < ow else cv2.INTER_AREA

            labelled: list[tuple[str, np.ndarray]] = []
            used: set[str] = set()
            for i in [front] + [j for j in usable if j != front]:
                filename, bgr = photos[i]
                if bgr.shape[:2] != (h, w):
                    warnings.append(f"{filename} 尺寸和正脸照片不同，已拉伸到 {w}x{h}，身体位置可能对不上")
                    bgr = cv2.resize(bgr, (w, h), interpolation=cv2.INTER_AREA)
                rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                out = cv2.resize(rgb[top : top + ch, left : left + cw], (ow, oh), interpolation=interp)
                label = re.sub(r"[^\w.-]", "_", Path(filename).stem) or f"angle{i}"
                while label in used:
                    label += "_"
                used.add(label)
                labelled.append((label, out))

            try:
                self.engine.load_images(labelled)
            except ValueError:
                if len(labelled) == 1:
                    raise ValueError("裁剪后没有检测到人脸，请换一张人脸更大、更清晰的照片")
                # a side angle lost its face after cropping: drop the ones that fail and keep the rest
                ok = []
                for label, img in labelled:
                    try:
                        self.engine.load_images([(label, img)])
                        ok.append((label, img))
                    except ValueError:
                        warnings.append(f"{label}: 裁剪后没有检测到人脸，已跳过")
                if not ok:
                    raise ValueError("裁剪后所有照片里都没有检测到人脸")
                labelled = ok
                self.engine.load_images(labelled)
            self.engine.recalibrate()
            sources = [{"name": s.label, "yaw": round(s.yaw, 1), "pitch": round(s.pitch, 1)} for s in self.engine.sources]
            max_yaw = self.engine.s.max_yaw

        sorted_yaws = sorted(s["yaw"] for s in sources)
        gaps = np.diff(sorted_yaws) if len(sorted_yaws) > 1 else []
        if len(gaps) and max(gaps) > 45:
            warnings.append(f"相邻两个角度相差 {max(gaps):.0f}°，切换时可能跳变，建议补一张中间角度")
        if len(gaps) and min(gaps) < 8:
            warnings.append("有两张照片角度几乎一样，其中一张是多余的")

        name = labelled[0][0]
        out_dir = UPLOAD_DIR / name
        if out_dir.exists():
            shutil.rmtree(out_dir)
        out_dir.mkdir(parents=True)
        manifest = {"size": [ow, oh], "crop": [left, top, cw, ch], "sources": []}
        for k, ((label, img), src) in enumerate(zip(labelled, sources)):
            fname = "front.png" if k == 0 else f"angle_{k:02d}_{label}.png"
            cv2.imwrite(str(out_dir / fname), cv2.cvtColor(img, cv2.COLOR_RGB2BGR))
            manifest["sources"].append({"file": fname, "origin": label, "yaw": src["yaw"], "pitch": src["pitch"]})
        (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False))

        n = len(sources)
        self.face_name = photos[front][0] if n == 1 else f"{photos[front][0]}（{n} 个角度）"
        for wmsg in warnings:
            print(f"[avatar-server] {wmsg}", flush=True)
        return {"face_name": self.face_name, "yaw": sources[0]["yaw"], "pitch": sources[0]["pitch"],
                "sources": sources, "max_yaw": round(max_yaw or 0, 1), "warnings": warnings}

    # ------------------------------------------------------------------ settings
    def get_settings(self) -> dict:
        s = self.engine.s
        return {"pose_gain": s.pose_gain, "exp_gain": s.exp_gain, "translate": s.translate, "mirror": self.mirror}

    def update_settings(self, patch: dict) -> dict:
        s = self.engine.s
        for k in ("pose_gain", "exp_gain", "translate"):
            if k in patch:
                setattr(s, k, patch[k])
        if "mirror" in patch:
            if bool(patch["mirror"]) != self.mirror:
                self.engine.recalibrate()  # a flipped face has a different neutral yaw/roll
            self.mirror = bool(patch["mirror"])
        return self.get_settings()

    def recalibrate(self) -> None:
        self.engine.recalibrate()

    # ------------------------------------------------------------------ streaming
    def status(self) -> dict:
        return {
            "state": self.state,
            "error": self.error,
            "fps": round(self.fps, 1),
            "input_fps": round(self.input_fps, 1),
            "track_ms": round(self.timings["track_ms"], 1),
            "render_ms": round(self.timings["render_ms"], 1),
            "face_name": self.face_name,
            "calibrated": self.engine._neutral is not None,
            "settings": self.get_settings(),
            "output": {"width": OUT_W, "height": OUT_H},
        }

    def start(self, width: int, height: int, fps: int, bitrate: str) -> dict:
        if not self.engine.sources:
            raise RuntimeError("还没有数字人照片，请先上传人物照片")
        self.stop()
        self._stop.clear()
        self.error = None
        self.state = "waiting_input"
        self.engine.recalibrate()
        self._thread = threading.Thread(target=self._run, args=(width, height, fps, bitrate), daemon=True)
        self._thread.start()
        return self.status()

    def stop(self) -> dict:
        self._stop.set()
        for p in list(self._procs):
            kill(p)
        if self._thread is not None:
            self._thread.join(timeout=5)
            self._thread = None
        self._procs.clear()
        self.state, self.fps, self.input_fps = "idle", 0.0, 0.0
        return self.status()

    def _spawn_writer(self, fps: int, bitrate: str) -> subprocess.Popen:
        cmd = [FFMPEG, "-hide_banner", "-loglevel", "error",
               "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{OUT_W}x{OUT_H}", "-r", str(fps), "-i", "-",
               "-c:v", "h264_videotoolbox", "-realtime", "1", "-b:v", bitrate, "-pix_fmt", "yuv420p",
               "-g", str(fps), "-bf", "0",
               "-f", "rtsp", "-rtsp_transport", "tcp", f"rtsp://127.0.0.1:{RTSP_PORT}/out"]
        p = subprocess.Popen(cmd, stdin=subprocess.PIPE)
        self._procs.append(p)
        return p

    def _reader(self, width: int, height: int, latest: dict, cond: threading.Condition) -> None:
        """Pull the client's webcam from MediaMTX; keep only the newest frame. Reconnects until stopped."""
        n_bytes = width * height * 3
        while not self._stop.is_set():
            cmd = [FFMPEG, "-hide_banner", "-loglevel", "error",
                   "-fflags", "nobuffer", "-flags", "low_delay", "-probesize", "32768", "-analyzeduration", "500000",
                   "-rtsp_transport", "tcp", "-i", f"rtsp://127.0.0.1:{RTSP_PORT}/in",
                   "-vf", f"scale={width}:{height}", "-fps_mode", "passthrough",
                   "-f", "rawvideo", "-pix_fmt", "bgr24", "-"]
            p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, bufsize=0)
            self._procs.append(p)
            n, t0 = 0, time.perf_counter()
            try:
                while not self._stop.is_set():
                    buf = bytearray()
                    while len(buf) < n_bytes:
                        chunk = p.stdout.read(n_bytes - len(buf))
                        if not chunk:
                            break
                        buf.extend(chunk)
                    if len(buf) < n_bytes:
                        break
                    with cond:
                        latest["frame"] = np.frombuffer(bytes(buf), np.uint8).reshape(height, width, 3)
                        latest["seq"] += 1
                        latest["t"] = time.monotonic()
                        cond.notify_all()
                    n += 1
                    now = time.perf_counter()
                    if now - t0 >= 2.0:
                        self.input_fps, n, t0 = n / (now - t0), 0, now
            finally:
                kill(p)
                if p in self._procs:
                    self._procs.remove(p)
            self.input_fps = 0.0
            if not self._stop.is_set():
                time.sleep(0.5)  # client not pushing yet (or reconnecting)

    def _run(self, width: int, height: int, fps: int, bitrate: str) -> None:
        """Pacer: writes the newest avatar image at a constant rate (repeats it while the engine is busy),
        so the output stream has steady timestamps whatever the render speed."""
        latest = {"frame": None, "seq": 0, "t": 0.0}
        cond = threading.Condition()
        self._last_img = self._fit(self.engine.sources[self.engine._cur].img_rgb)
        threading.Thread(target=self._reader, args=(width, height, latest, cond), daemon=True).start()
        threading.Thread(target=self._process_loop, args=(latest, cond), daemon=True).start()
        out_fps = min(fps, 30)
        period = 1.0 / out_fps
        writer = self._spawn_writer(out_fps, bitrate)
        next_t = time.perf_counter()
        try:
            while not self._stop.is_set():
                if writer.poll() is not None:  # MediaMTX restarted etc.
                    if writer in self._procs:
                        self._procs.remove(writer)
                    time.sleep(0.5)
                    writer = self._spawn_writer(out_fps, bitrate)
                try:
                    writer.stdin.write(self._last_img.tobytes())
                except (BrokenPipeError, ValueError):
                    kill(writer)
                if time.monotonic() - latest["t"] > 2.0 and self.state != "error":
                    self.state = "waiting_input"
                next_t += period
                delay = next_t - time.perf_counter()
                if delay > 0:
                    time.sleep(delay)
                else:
                    next_t = time.perf_counter()
        finally:
            with cond:
                cond.notify_all()
            kill(writer)

    def _process_loop(self, latest: dict, cond: threading.Condition) -> None:
        seq, n, t_rep = 0, 0, time.perf_counter()
        acc = {"track_ms": 0.0, "render_ms": 0.0}
        try:
            while not self._stop.is_set():
                with cond:
                    cond.wait_for(lambda: latest["seq"] != seq or self._stop.is_set(), timeout=1.0)
                    frame, new_seq = latest["frame"], latest["seq"]
                if self._stop.is_set() or new_seq == seq or frame is None:
                    continue
                seq = new_seq
                if self.mirror:
                    frame = cv2.flip(frame, 1)
                with self.lock:
                    res = self.engine.process(frame)
                self._last_img = self._fit(res.image_rgb)
                if res.tracked:
                    self.state = "running"
                elif res.source_label == "LOOK AT CAMERA":
                    self.state = "calibrating"
                else:
                    self.state = "no_face"
                for k in acc:
                    acc[k] += res.timings.get(k, 0.0)
                n += 1
                now = time.perf_counter()
                if now - t_rep >= 2.0:
                    self.fps = n / (now - t_rep)
                    self.timings = {k: v / n for k, v in acc.items()}
                    n, t_rep, acc = 0, now, dict.fromkeys(acc, 0.0)
        except Exception as exc:  # surface to the client instead of dying silently
            self.state, self.error = "error", f"{type(exc).__name__}: {exc}"
            print(f"[avatar-server] render loop crashed: {self.error}", flush=True)

    @staticmethod
    def _fit(rgb: np.ndarray) -> np.ndarray:
        if rgb.shape[1] == OUT_W and rgb.shape[0] == OUT_H:
            return np.ascontiguousarray(rgb)
        return cv2.resize(rgb, (OUT_W, OUT_H), interpolation=cv2.INTER_AREA)


# ----------------------------------------------------------------------------- HTTP
service: Optional[AvatarService] = None


@asynccontextmanager
async def lifespan(_app: FastAPI):
    global service
    service = AvatarService()
    yield
    service.stop()


app = FastAPI(title="DeepCam Avatar Service", version="1.0.0", lifespan=lifespan)


def svc() -> AvatarService:
    if service is None:
        raise HTTPException(status_code=503, detail="模型尚未初始化完成")
    return service


def resolve_host(request: Request) -> str:
    h = request.headers.get("host", "").split(":")[0].strip()
    return h if h and h not in ("0.0.0.0", "127.0.0.1", "localhost") else PUBLIC_HOST


class SettingsPatch(BaseModel):
    pose_gain: Optional[float] = Field(default=None, ge=0.0, le=2.0)
    exp_gain: Optional[float] = Field(default=None, ge=0.0, le=2.0)
    translate: Optional[bool] = None
    mirror: Optional[bool] = None


class StartRequest(BaseModel):
    width: int = Field(default=640, ge=160, le=1920)
    height: int = Field(default=480, ge=120, le=1080)
    fps: int = Field(default=25, ge=5, le=60)
    bitrate: str = Field(default="3M")
    settings: Optional[SettingsPatch] = None


@app.get("/api/health")
def health():
    s = svc()
    return {"ok": True, "mode": "avatar", "model_loaded": True, "hostname": socket.gethostname(),
            "device": str(s.wrapper.device), "face_name": s.face_name, "has_avatar": bool(s.engine.sources)}


@app.post("/api/face")
async def upload_face(file: Optional[UploadFile] = File(None), files: list[UploadFile] = File(default=[])):
    """One photo in `file` (old clients), or several angles of the same person in `files`."""
    uploads = ([file] if file is not None else []) + list(files)
    if not uploads:
        raise HTTPException(status_code=400, detail="没有收到图片")
    items = []
    for up in uploads:
        data = await up.read()
        if not data:
            raise HTTPException(status_code=400, detail=f"上传文件为空: {up.filename}")
        items.append((data, Path(up.filename or "face.jpg").name))
    try:
        # Off the event loop: building the avatar waits for the GPU lock, and blocking here would make
        # /api/health and /api/status time out on every client ("无法连接服务器").
        info = await run_in_threadpool(svc().set_faces, items)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    return {"ok": True, **info}


@app.get("/api/settings")
def get_settings():
    return {"ok": True, "settings": svc().get_settings()}


@app.post("/api/settings")
def update_settings(body: SettingsPatch):
    return {"ok": True, "settings": svc().update_settings(body.model_dump(exclude_none=True))}


@app.post("/api/recalibrate")
def recalibrate():
    svc().recalibrate()
    return {"ok": True}


@app.post("/api/start")
def start(request: Request, body: StartRequest = StartRequest()):
    s = svc()
    if body.settings is not None:
        s.update_settings(body.settings.model_dump(exclude_none=True))
    try:
        st = s.start(body.width, body.height, body.fps, body.bitrate)
    except RuntimeError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    return {"ok": True, "status": st, "urls": stream_urls(resolve_host(request)), "output": st["output"]}


@app.post("/api/stop")
def stop():
    return {"ok": True, "status": svc().stop()}


@app.get("/api/status")
def status(request: Request):
    return {"ok": True, "status": svc().status(), "urls": stream_urls(resolve_host(request))}
