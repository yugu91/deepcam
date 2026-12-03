import os
import subprocess
import threading
import time
from pathlib import Path
from typing import Optional

import onnxruntime

onnxruntime.preload_dlls()

import cv2
import insightface
import numpy as np
from insightface.app import FaceAnalysis

# Outer mouth contour indices in InsightFace 2d106det landmarks
MOUTH_106_INDICES = [52, 55, 56, 53, 59, 58, 61, 68, 67, 71, 63, 64]

DEFAULT_SETTINGS = {
    "enhancer": "none",       # none | gpen_256 | gpen_512
    "enhance_blend": 0.7,     # 0.0 - 1.0
    "mouth_mask": False,      # preserve original mouth when speaking
    "many_faces": False,      # False = largest face only, True = all faces
    "mirror": False,          # horizontal flip
    "sharpness": 0.0,         # 0.0 - 1.0
    "beauty": 0.0,            # 0.0 - 1.0 (lightweight bilateral smoothing)
    "brightness": 0,          # -50 to 50
    "contrast": 1.0,          # 0.5 to 1.5
}


class GPENEnhancer:
    """ONNXRuntime GPU wrapper for GPEN-BFR-256 / GPEN-BFR-512 face enhancement."""

    def __init__(self, model_path: str, size: int, providers: list[str]) -> None:
        self.size = size
        opts = onnxruntime.SessionOptions()
        opts.log_severity_level = 3
        self.session = onnxruntime.InferenceSession(model_path, sess_options=opts, providers=providers)
        self.input_name = self.session.get_inputs()[0].name

    def enhance_face(self, frame: np.ndarray, bbox: np.ndarray, blend: float = 0.7) -> np.ndarray:
        h, w = frame.shape[:2]
        x1, y1, x2, y2 = [float(v) for v in bbox[:4]]
        bw, bh = x2 - x1, y2 - y1
        if bw < 16 or bh < 16:
            return frame

        cx, cy = (x1 + x2) * 0.5, (y1 + y2) * 0.5
        side = max(bw, bh) * 1.35
        nx1 = max(0, int(cx - side * 0.5))
        ny1 = max(0, int(cy - side * 0.5))
        nx2 = min(w, int(cx + side * 0.5))
        ny2 = min(h, int(cy + side * 0.5))
        if nx2 - nx1 < 16 or ny2 - ny1 < 16:
            return frame

        crop = frame[ny1:ny2, nx1:nx2]
        resized = cv2.resize(crop, (self.size, self.size), interpolation=cv2.INTER_LINEAR)

        inp = resized[:, :, ::-1].astype(np.float32) / 127.5 - 1.0
        inp = np.transpose(inp, (2, 0, 1))[None, ...]

        out = self.session.run(None, {self.input_name: inp})[0][0]
        out = np.transpose(out, (1, 2, 0))
        out = np.clip((out + 1.0) * 127.5, 0, 255).astype(np.uint8)
        out_bgr = out[:, :, ::-1]
        out_crop = cv2.resize(out_bgr, (nx2 - nx1, ny2 - ny1), interpolation=cv2.INTER_LINEAR)

        ch, cw = ny2 - ny1, nx2 - nx1
        mask = np.zeros((ch, cw), dtype=np.float32)
        cv2.ellipse(
            mask,
            (cw // 2, ch // 2),
            (max(1, int(cw * 0.44)), max(1, int(ch * 0.46))),
            0,
            0,
            360,
            1.0,
            -1,
        )
        k = max(3, (min(ch, cw) // 8) | 1)
        mask = cv2.GaussianBlur(mask, (k, k), 0) * float(np.clip(blend, 0.0, 1.0))
        mask3 = mask[:, :, None]

        blended = (out_crop.astype(np.float32) * mask3 + crop.astype(np.float32) * (1.0 - mask3)).astype(np.uint8)
        frame[ny1:ny2, nx1:nx2] = blended
        return frame


class FaceSwapEngine:
    """Preloads InsightFace + inswapper_128 on GPU and runs a single-session swap pipeline."""

    def __init__(
        self,
        model_path: str,
        det_size: int = 320,
        providers: Optional[list[str]] = None,
    ) -> None:
        self.model_path = model_path
        self.models_dir = Path(model_path).resolve().parent
        self.providers = providers or ["CUDAExecutionProvider", "CPUExecutionProvider"]

        self.app = FaceAnalysis(
            name="buffalo_l",
            providers=self.providers,
            allowed_modules=["detection", "recognition", "landmark_2d_106"],
        )
        self.app.prepare(ctx_id=0, det_size=(det_size, det_size))
        self.swapper = insightface.model_zoo.get_model(model_path, providers=self.providers)

        self._lock = threading.Lock()
        self._enhancer_lock = threading.Lock()
        self._enhancers: dict[str, GPENEnhancer] = {}

        self._src_face = None
        self._face_name: Optional[str] = None
        self._settings: dict = dict(DEFAULT_SETTINGS)

        self._state = "idle"  # idle | waiting_input | running | error
        self._error: Optional[str] = None
        self._fps: float = 0.0
        self._frames_processed: int = 0
        self._config: dict = {}

        self._stop_event = threading.Event()
        self._worker_thread: Optional[threading.Thread] = None
        self._reader_proc: Optional[subprocess.Popen] = None
        self._writer_proc: Optional[subprocess.Popen] = None

    def available_enhancers(self) -> list[str]:
        avail = ["none"]
        if (self.models_dir / "GPEN-BFR-256.onnx").exists():
            avail.append("gpen_256")
        if (self.models_dir / "GPEN-BFR-512.onnx").exists():
            avail.append("gpen_512")
        return avail

    def _get_enhancer(self, name: str) -> Optional[GPENEnhancer]:
        if name == "none":
            return None
        with self._enhancer_lock:
            if name in self._enhancers:
                return self._enhancers[name]
            mapping = {
                "gpen_256": ("GPEN-BFR-256.onnx", 256),
                "gpen_512": ("GPEN-BFR-512.onnx", 512),
            }
            if name not in mapping:
                return None
            fname, size = mapping[name]
            path = self.models_dir / fname
            if not path.exists():
                return None
            enh = GPENEnhancer(str(path), size=size, providers=self.providers)
            self._enhancers[name] = enh
            return enh

    def get_settings(self) -> dict:
        with self._lock:
            return dict(self._settings)

    def update_settings(self, patch: dict) -> dict:
        with self._lock:
            s = dict(self._settings)
            if "enhancer" in patch and patch["enhancer"] in self.available_enhancers():
                s["enhancer"] = patch["enhancer"]
            if "enhance_blend" in patch:
                s["enhance_blend"] = float(np.clip(float(patch["enhance_blend"]), 0.0, 1.0))
            if "mouth_mask" in patch:
                s["mouth_mask"] = bool(patch["mouth_mask"])
            if "many_faces" in patch:
                s["many_faces"] = bool(patch["many_faces"])
            if "mirror" in patch:
                s["mirror"] = bool(patch["mirror"])
            if "sharpness" in patch:
                s["sharpness"] = float(np.clip(float(patch["sharpness"]), 0.0, 1.0))
            if "beauty" in patch:
                s["beauty"] = float(np.clip(float(patch["beauty"]), 0.0, 1.0))
            if "brightness" in patch:
                s["brightness"] = int(np.clip(int(patch["brightness"]), -50, 50))
            if "contrast" in patch:
                s["contrast"] = float(np.clip(float(patch["contrast"]), 0.5, 1.5))
            self._settings = s
            return dict(self._settings)

    def set_face_from_bytes(self, image_bytes: bytes, filename: str) -> dict:
        arr = np.frombuffer(image_bytes, dtype=np.uint8)
        img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if img is None:
            raise ValueError("无法解析图片文件，请上传有效的 JPG/PNG 图片")

        faces = self.app.get(img)
        if not faces:
            raise ValueError("图片中未检测到人脸，请更换清晰正面人像")

        best_face = max(faces, key=lambda f: float(f.det_score))
        with self._lock:
            self._src_face = best_face
            self._face_name = filename
        return {
            "filename": filename,
            "det_score": round(float(best_face.det_score), 4),
            "faces_found": len(faces),
        }

    def has_face(self) -> bool:
        with self._lock:
            return self._src_face is not None

    def status(self) -> dict:
        with self._lock:
            return {
                "state": self._state,
                "error": self._error,
                "fps": round(self._fps, 1),
                "frames_processed": self._frames_processed,
                "face_name": self._face_name,
                "has_face": self._src_face is not None,
                "config": dict(self._config),
                "settings": dict(self._settings),
                "available_enhancers": self.available_enhancers(),
            }

    def start(
        self,
        input_url: str,
        output_url: str,
        width: int = 640,
        height: int = 480,
        fps: int = 30,
        bitrate: str = "2500k",
    ) -> dict:
        if not self.has_face():
            raise RuntimeError("请先上传人物源图（POST /api/face）")

        self.stop()

        self._stop_event.clear()
        with self._lock:
            self._state = "waiting_input"
            self._error = None
            self._fps = 0.0
            self._frames_processed = 0
            self._config = {
                "input_url": input_url,
                "output_url": output_url,
                "width": width,
                "height": height,
                "fps": fps,
                "bitrate": bitrate,
            }

        self._worker_thread = threading.Thread(
            target=self._run_loop,
            args=(input_url, output_url, width, height, fps, bitrate),
            daemon=True,
            name="deepcam-swap-worker",
        )
        self._worker_thread.start()
        return self.status()

    def stop(self) -> dict:
        self._stop_event.set()
        self._terminate_proc(self._reader_proc)
        self._terminate_proc(self._writer_proc)
        self._reader_proc = None
        self._writer_proc = None

        if self._worker_thread and self._worker_thread.is_alive():
            self._worker_thread.join(timeout=5.0)
        self._worker_thread = None

        with self._lock:
            self._state = "idle"
            self._fps = 0.0
        return self.status()

    @staticmethod
    def _apply_mouth_mask(orig_frame: np.ndarray, swapped_frame: np.ndarray, face) -> np.ndarray:
        lmk = getattr(face, "landmark_2d_106", None)
        if lmk is None or len(lmk) < 72:
            return swapped_frame
        pts = np.array([lmk[i] for i in MOUTH_106_INDICES], dtype=np.int32)
        hull = cv2.convexHull(pts)
        mask = np.zeros(orig_frame.shape[:2], dtype=np.float32)
        cv2.fillConvexPoly(mask, hull, 1.0)
        mask = cv2.dilate(mask, np.ones((5, 5), np.uint8), iterations=1)
        mask = cv2.GaussianBlur(mask, (15, 15), 0)
        mask3 = mask[:, :, None]
        return (orig_frame.astype(np.float32) * mask3 + swapped_frame.astype(np.float32) * (1.0 - mask3)).astype(
            np.uint8
        )

    def _process_frame(self, frame: np.ndarray, src_face, settings: dict) -> np.ndarray:
        if settings.get("mirror"):
            frame = cv2.flip(frame, 1)

        if src_face is not None:
            faces = self.app.get(frame)
            if faces:
                if not settings.get("many_faces"):
                    faces = [max(faces, key=lambda f: (f.bbox[2] - f.bbox[0]) * (f.bbox[3] - f.bbox[1]))]

                orig_for_mouth = frame.copy() if settings.get("mouth_mask") else None
                enhancer_name = settings.get("enhancer", "none")
                enhancer = self._get_enhancer(enhancer_name) if enhancer_name != "none" else None
                enhance_blend = settings.get("enhance_blend", 0.7)

                for f in faces:
                    frame = self.swapper.get(frame, f, src_face, paste_back=True)
                    if enhancer is not None:
                        frame = enhancer.enhance_face(frame, f.bbox, blend=enhance_blend)
                    if orig_for_mouth is not None:
                        frame = self._apply_mouth_mask(orig_for_mouth, frame, f)

        beauty = settings.get("beauty", 0.0)
        if beauty > 0.01:
            smooth = cv2.bilateralFilter(frame, d=5, sigmaColor=40, sigmaSpace=40)
            frame = cv2.addWeighted(smooth, beauty * 0.7, frame, 1.0 - beauty * 0.7, 0)

        sharpness = settings.get("sharpness", 0.0)
        if sharpness > 0.01:
            blur = cv2.GaussianBlur(frame, (0, 0), 1.5)
            frame = cv2.addWeighted(frame, 1.0 + sharpness * 0.8, blur, -sharpness * 0.8, 0)

        brightness = settings.get("brightness", 0)
        contrast = settings.get("contrast", 1.0)
        if brightness != 0 or abs(contrast - 1.0) > 0.01:
            frame = cv2.convertScaleAbs(frame, alpha=contrast, beta=brightness)

        return frame

    @staticmethod
    def _terminate_proc(proc: Optional[subprocess.Popen]) -> None:
        if proc is None:
            return
        try:
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=2.0)
                except subprocess.TimeoutExpired:
                    proc.kill()
        except Exception:
            pass

    def _spawn_reader(self, input_url: str, width: int, height: int) -> subprocess.Popen:
        cmd = [
            "ffmpeg",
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
            "-rtsp_transport",
            "tcp",
            "-i",
            input_url,
            "-vf",
            f"scale={width}:{height}",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "bgr24",
            "-",
        ]
        return subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, bufsize=0)

    def _spawn_writer(
        self, output_url: str, width: int, height: int, fps: int, bitrate: str
    ) -> subprocess.Popen:
        cmd = [
            "ffmpeg",
            "-hide_banner",
            "-loglevel",
            "warning",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "bgr24",
            "-s",
            f"{width}x{height}",
            "-r",
            str(fps),
            "-i",
            "-",
            "-c:v",
            "h264_nvenc",
            "-preset",
            "p1",
            "-tune",
            "ull",
            "-rc",
            "cbr",
            "-b:v",
            bitrate,
            "-maxrate",
            bitrate,
            "-bufsize",
            bitrate,
            "-g",
            str(max(10, fps // 2)),
            "-bf",
            "0",
            "-pix_fmt",
            "yuv420p",
            "-f",
            "rtsp",
            "-rtsp_transport",
            "tcp",
            output_url,
        ]
        return subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, bufsize=0)

    @staticmethod
    def _read_exact(stream, num_bytes: int) -> Optional[bytes]:
        buf = bytearray()
        while len(buf) < num_bytes:
            chunk = stream.read(num_bytes - len(buf))
            if not chunk:
                return None
            buf.extend(chunk)
        return bytes(buf)

    def _run_loop(
        self,
        input_url: str,
        output_url: str,
        width: int,
        height: int,
        fps: int,
        bitrate: str,
    ) -> None:
        frame_bytes = width * height * 3

        while not self._stop_event.is_set():
            with self._lock:
                self._state = "waiting_input"
                self._fps = 0.0

            reader = self._spawn_reader(input_url, width, height)
            self._reader_proc = reader

            first_raw = self._read_exact(reader.stdout, frame_bytes)
            if first_raw is None:
                self._terminate_proc(reader)
                self._reader_proc = None
                if self._stop_event.is_set():
                    break
                time.sleep(0.5)
                continue

            writer = self._spawn_writer(output_url, width, height, fps, bitrate)
            self._writer_proc = writer

            latest_lock = threading.Lock()
            latest_frame: list[Optional[bytes]] = [first_raw]
            frame_event = threading.Event()
            frame_event.set()
            reader_dead = threading.Event()

            def _reader_thread() -> None:
                try:
                    while not self._stop_event.is_set():
                        raw = self._read_exact(reader.stdout, frame_bytes)
                        if raw is None:
                            break
                        with latest_lock:
                            latest_frame[0] = raw
                        frame_event.set()
                finally:
                    reader_dead.set()
                    frame_event.set()

            rt = threading.Thread(target=_reader_thread, daemon=True)
            rt.start()

            with self._lock:
                self._state = "running"
                self._error = None

            t0 = time.time()
            n = 0

            try:
                while not self._stop_event.is_set() and not reader_dead.is_set():
                    if not frame_event.wait(timeout=0.5):
                        continue
                    frame_event.clear()

                    with latest_lock:
                        raw = latest_frame[0]
                        latest_frame[0] = None
                    if raw is None:
                        continue

                    frame = np.frombuffer(raw, dtype=np.uint8).reshape((height, width, 3)).copy()

                    with self._lock:
                        src_face = self._src_face
                        settings = dict(self._settings)

                    frame = self._process_frame(frame, src_face, settings)

                    if writer.poll() is not None:
                        break
                    try:
                        writer.stdin.write(frame.tobytes())
                    except BrokenPipeError:
                        break

                    n += 1
                    now = time.time()
                    if now - t0 >= 1.0:
                        with self._lock:
                            self._fps = n / (now - t0)
                            self._frames_processed += n
                        n, t0 = 0, now
            except Exception as exc:
                with self._lock:
                    self._state = "error"
                    self._error = str(exc)
            finally:
                self._terminate_proc(reader)
                self._terminate_proc(writer)
                self._reader_proc = None
                self._writer_proc = None
                rt.join(timeout=2.0)

            if not self._stop_event.is_set():
                time.sleep(0.5)

        with self._lock:
            if self._state != "error":
                self._state = "idle"
            self._fps = 0.0
