import io
import os
import socket
import zipfile
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Optional

from fastapi import FastAPI, File, HTTPException, Request, UploadFile
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from swap_worker import FaceSwapEngine

BASE_DIR = Path(__file__).resolve().parent.parent
UPLOAD_DIR = BASE_DIR / "uploads"
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
WINDOWS_CLIENT_DIR = BASE_DIR / "windows_client"

DEFAULT_MODEL_PATH = os.environ.get(
    "DEEPCAM_MODEL_PATH",
    str(Path.home() / "deep-live-cam" / "models" / "inswapper_128.onnx"),
)
PUBLIC_HOST = os.environ.get("DEEPCAM_PUBLIC_HOST", "192.168.0.3")
RTSP_PORT = int(os.environ.get("DEEPCAM_RTSP_PORT", "8554"))
RTMP_PORT = int(os.environ.get("DEEPCAM_RTMP_PORT", "1935"))
SRT_PORT = int(os.environ.get("DEEPCAM_SRT_PORT", "8890"))
DET_SIZE = int(os.environ.get("DEEPCAM_DET_SIZE", "320"))

engine: Optional[FaceSwapEngine] = None


def _stream_urls(host: str) -> dict:
    return {
        "ingest_rtsp": f"rtsp://{host}:{RTSP_PORT}/in",
        "obs_rtsp": f"rtsp://{host}:{RTSP_PORT}/out",
        "obs_rtmp": f"rtmp://{host}:{RTMP_PORT}/out",
        "obs_srt": f"srt://{host}:{SRT_PORT}?streamid=read:out",
    }


def _resolve_host(request: Request) -> str:
    host_header = request.headers.get("host", "")
    if host_header:
        h = host_header.split(":")[0].strip()
        if h and h not in ("0.0.0.0", "127.0.0.1", "localhost"):
            return h
    return PUBLIC_HOST


@asynccontextmanager
async def lifespan(_app: FastAPI):
    global engine
    engine = FaceSwapEngine(model_path=DEFAULT_MODEL_PATH, det_size=DET_SIZE)
    yield
    if engine is not None:
        engine.stop()


app = FastAPI(title="DeepCam GPU Face-Swap Service", version="1.0.0", lifespan=lifespan)


class SettingsPatch(BaseModel):
    enhancer: Optional[str] = None
    enhance_blend: Optional[float] = Field(default=None, ge=0.0, le=1.0)
    mouth_mask: Optional[bool] = None
    many_faces: Optional[bool] = None
    mirror: Optional[bool] = None
    sharpness: Optional[float] = Field(default=None, ge=0.0, le=1.0)
    beauty: Optional[float] = Field(default=None, ge=0.0, le=1.0)
    brightness: Optional[int] = Field(default=None, ge=-50, le=50)
    contrast: Optional[float] = Field(default=None, ge=0.5, le=1.5)


class StartRequest(BaseModel):
    width: int = Field(default=640, ge=160, le=1920)
    height: int = Field(default=480, ge=120, le=1080)
    fps: int = Field(default=30, ge=5, le=60)
    bitrate: str = Field(default="2500k")
    settings: Optional[SettingsPatch] = None


@app.get("/api/health")
def health():
    return {
        "ok": True,
        "model_loaded": engine is not None,
        "model_path": DEFAULT_MODEL_PATH,
        "hostname": socket.gethostname(),
    }


@app.post("/api/face")
async def upload_face(file: UploadFile = File(...)):
    if engine is None:
        raise HTTPException(status_code=503, detail="模型尚未初始化完成")

    data = await file.read()
    if not data:
        raise HTTPException(status_code=400, detail="上传文件为空")

    safe_name = Path(file.filename or "face.jpg").name
    try:
        info = engine.set_face_from_bytes(data, safe_name)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))

    (UPLOAD_DIR / safe_name).write_bytes(data)
    return {"ok": True, **info}


@app.get("/api/settings")
def get_settings():
    if engine is None:
        raise HTTPException(status_code=503, detail="模型尚未初始化完成")
    return {
        "ok": True,
        "settings": engine.get_settings(),
        "available_enhancers": engine.available_enhancers(),
    }


@app.post("/api/settings")
def update_settings(body: SettingsPatch):
    if engine is None:
        raise HTTPException(status_code=503, detail="模型尚未初始化完成")
    patch = body.model_dump(exclude_none=True)
    updated = engine.update_settings(patch)
    return {"ok": True, "settings": updated}


@app.post("/api/start")
def start_swap(request: Request, body: StartRequest = StartRequest()):
    if engine is None:
        raise HTTPException(status_code=503, detail="模型尚未初始化完成")

    if body.settings is not None:
        engine.update_settings(body.settings.model_dump(exclude_none=True))

    try:
        st = engine.start(
            input_url=f"rtsp://127.0.0.1:{RTSP_PORT}/in",
            output_url=f"rtsp://127.0.0.1:{RTSP_PORT}/out",
            width=body.width,
            height=body.height,
            fps=body.fps,
            bitrate=body.bitrate,
        )
    except RuntimeError as exc:
        raise HTTPException(status_code=400, detail=str(exc))

    host = _resolve_host(request)
    return {"ok": True, "status": st, "urls": _stream_urls(host)}


@app.post("/api/stop")
def stop_swap():
    if engine is None:
        raise HTTPException(status_code=503, detail="模型尚未初始化完成")
    st = engine.stop()
    return {"ok": True, "status": st}


@app.get("/api/status")
def get_status(request: Request):
    if engine is None:
        raise HTTPException(status_code=503, detail="模型尚未初始化完成")
    host = _resolve_host(request)
    return {"ok": True, "status": engine.status(), "urls": _stream_urls(host)}


@app.get("/api/client.zip")
def download_windows_client():
    if not WINDOWS_CLIENT_DIR.exists():
        raise HTTPException(status_code=404, detail="windows_client 目录不存在")

    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for p in sorted(WINDOWS_CLIENT_DIR.rglob("*")):
            if p.is_file() and "__pycache__" not in p.parts:
                zf.write(p, arcname=str(Path("deepcam_windows_client") / p.relative_to(WINDOWS_CLIENT_DIR)))
    buf.seek(0)
    return StreamingResponse(
        buf,
        media_type="application/zip",
        headers={"Content-Disposition": 'attachment; filename="deepcam_windows_client.zip"'},
    )
