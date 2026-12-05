import os
import shutil
import subprocess
import sys
import threading
import time
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox, ttk
from typing import Optional

import cv2
import numpy as np
import requests
from PIL import Image, ImageTk

try:
    import pyvirtualcam
except ImportError:
    pyvirtualcam = None

CREATE_NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)


def find_ffmpeg() -> Optional[str]:
    """优先使用客户端目录自带的 ffmpeg（ffmpeg/ffmpeg.exe），找不到再查系统 PATH。"""
    if getattr(sys, "frozen", False):  # PyInstaller 打包后
        base = Path(sys.executable).resolve().parent
    else:
        base = Path(__file__).resolve().parent
    for cand in (base / "ffmpeg" / "ffmpeg.exe", base / "ffmpeg.exe", base / "ffmpeg" / "ffmpeg", base / "ffmpeg" / "bin" / "ffmpeg.exe"):
        if cand.suffix == ".exe" and not sys.platform.startswith("win"):
            continue
        if cand.is_file():
            return str(cand)
    found = shutil.which("ffmpeg")
    if found:
        return found
    # macOS: 从 Finder 启动的 .app 拿不到 shell 的 PATH，补查 Homebrew 常见位置
    for cand in ("/opt/homebrew/bin/ffmpeg", "/usr/local/bin/ffmpeg"):
        if Path(cand).is_file():
            return cand
    return None


FFMPEG_BIN = find_ffmpeg()
DEFAULT_SERVER = "http://192.168.0.2:8000"
MAX_ANGLES = 7  # 和服务器 avatar_server.MAX_ANGLES 一致
SERVER_CHOICES = [
    "http://192.168.0.2:8000",   # Mac Studio：数字人（LivePortrait）
    "http://192.168.0.3:8000",   # GPU 服务器：换脸
]

ENHANCER_OPTIONS = [
    ("关闭 (最快)", "none"),
    ("GPEN-256 (推荐实时高清)", "gpen_256"),
    ("GPEN-512 (超清/帧率略降)", "gpen_512"),
]
ENHANCER_LABEL_TO_KEY = {label: key for label, key in ENHANCER_OPTIONS}


def read_exact(stream, num_bytes: int) -> Optional[bytes]:
    buf = bytearray()
    while len(buf) < num_bytes:
        chunk = stream.read(num_bytes - len(buf))
        if not chunk:
            return None
        buf.extend(chunk)
    return bytes(buf)


def terminate_proc(proc: Optional[subprocess.Popen]) -> None:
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


class DeepCamClientApp:
    def __init__(self, root: tk.Tk) -> None:
        self.root = root
        self.root.title("DeepCam 客户端 - 数字人 / 实时换脸 & 虚拟摄像头")
        self.root.geometry("720x800")
        self.root.resizable(False, False)

        self.face_paths: list[str] = []   # 数字人可多张：同一人的正脸 + 左/右侧脸；换脸只用第一张
        self.face_thumb = None
        self.running = False
        self.stop_event = threading.Event()
        self.push_thread: Optional[threading.Thread] = None
        self.pull_thread: Optional[threading.Thread] = None
        self.push_proc: Optional[subprocess.Popen] = None
        self.pull_proc: Optional[subprocess.Popen] = None
        self._settings_timer = None
        self.server_mode = "avatar"      # "avatar" (Mac Studio 数字人) or "swap" (GPU 换脸)，由 /api/health 判断
        self.server_has_avatar = False
        self._preview_win: Optional[tk.Toplevel] = None
        self._preview_label: Optional[ttk.Label] = None
        self._preview_img = None
        self._preview_frame: Optional[np.ndarray] = None
        self._preview_seq = 0
        self._preview_shown = 0

        self.server_var = tk.StringVar(value=DEFAULT_SERVER)
        self.cam_var = tk.StringVar(value="0")
        self.res_var = tk.StringVar(value="640x480")
        self.fps_var = tk.StringVar(value="30")
        self.enable_vcam_var = tk.BooleanVar(value=True)
        self.enable_preview_var = tk.BooleanVar(value=False)

        self.enhancer_label_var = tk.StringVar(value=ENHANCER_OPTIONS[0][0])
        self.enhance_blend_var = tk.DoubleVar(value=0.7)
        self.mouth_mask_var = tk.BooleanVar(value=False)
        self.many_faces_var = tk.BooleanVar(value=False)
        self.mirror_var = tk.BooleanVar(value=False)
        self.beauty_var = tk.DoubleVar(value=0.0)
        self.sharpness_var = tk.DoubleVar(value=0.0)
        self.brightness_var = tk.IntVar(value=0)
        self.contrast_var = tk.DoubleVar(value=1.0)

        self.pose_gain_var = tk.DoubleVar(value=1.0)
        self.exp_gain_var = tk.DoubleVar(value=1.0)
        self.translate_var = tk.BooleanVar(value=True)
        self.mode_var = tk.StringVar(value="模式: 检测中...")

        self.face_label_var = tk.StringVar(value="未选择人物图片")
        self.status_var = tk.StringVar(value="状态: 未启动")
        self.vcam_status_var = tk.StringVar(value="虚拟摄像头: 未运行")

        self.rtsp_var = tk.StringVar(value="rtsp://192.168.0.2:8554/out")
        self.rtmp_var = tk.StringVar(value="rtmp://192.168.0.2:1935/out")
        self.srt_var = tk.StringVar(value="srt://192.168.0.2:8890?streamid=read:out")

        self._build_ui()
        self.root.protocol("WM_DELETE_WINDOW", self._on_close)
        self._apply_mode("avatar")
        self._detect_mode_async()

    def _build_ui(self) -> None:
        pad = {"padx": 10, "pady": 4}

        cfg = ttk.LabelFrame(self.root, text="1. 服务器与本地摄像头配置", padding=8)
        cfg.pack(fill="x", **pad)

        ttk.Label(cfg, text="服务器地址:").grid(row=0, column=0, sticky="w")
        server_cb = ttk.Combobox(cfg, textvariable=self.server_var, values=SERVER_CHOICES, width=36)
        server_cb.grid(row=0, column=1, columnspan=3, sticky="we", padx=5)
        server_cb.bind("<<ComboboxSelected>>", lambda _e: self._detect_mode_async())
        server_cb.bind("<FocusOut>", lambda _e: self._detect_mode_async())
        ttk.Button(cfg, text="测试连接", command=self._test_connection).grid(row=0, column=4, padx=4)
        ttk.Label(cfg, textvariable=self.mode_var, foreground="#2a6").grid(row=2, column=0, columnspan=6, sticky="w", pady=(6, 0))

        ttk.Label(cfg, text="摄像头编号:").grid(row=1, column=0, sticky="w", pady=(6, 0))
        ttk.Combobox(cfg, textvariable=self.cam_var, values=["0", "1", "2", "3"], width=6).grid(
            row=1, column=1, sticky="w", padx=5, pady=(6, 0)
        )

        ttk.Label(cfg, text="分辨率:").grid(row=1, column=2, sticky="e", pady=(6, 0))
        ttk.Combobox(
            cfg,
            textvariable=self.res_var,
            values=["640x480", "960x540", "1280x720"],
            width=11,
            state="readonly",
        ).grid(row=1, column=3, sticky="w", padx=5, pady=(6, 0))

        ttk.Label(cfg, text="帧率:").grid(row=1, column=4, sticky="w", pady=(6, 0))
        ttk.Combobox(cfg, textvariable=self.fps_var, values=["20", "25", "30"], width=5, state="readonly").grid(
            row=1, column=5, sticky="w", padx=2, pady=(6, 0)
        )

        face_frame = ttk.LabelFrame(self.root, text="2. 选择人物照片（支持运行中实时切换）", padding=8)
        face_frame.pack(fill="x", **pad)
        self.face_frame = face_frame

        self.thumb_label = ttk.Label(face_frame, text="无预览", width=12, anchor="center", relief="groove")
        self.thumb_label.grid(row=0, column=0, rowspan=2, padx=(0, 12))

        ttk.Label(face_frame, textvariable=self.face_label_var, width=50).grid(row=0, column=1, sticky="w")
        ttk.Button(face_frame, text="选择人物图片...", command=self._choose_face).grid(row=1, column=1, sticky="w", pady=(4, 0))
        self.face_hint = ttk.Label(
            face_frame, foreground="#666",
            text="多角度：在文件框里按住 Ctrl 一次选多张（正脸 + 左/右侧脸，同一人、同一构图），转头幅度更大",
        )
        self.face_hint.grid(row=2, column=0, columnspan=2, sticky="w", pady=(4, 0))

        # 数字人参数（Mac Studio LivePortrait）
        av = ttk.LabelFrame(self.root, text="3. 数字人动作参数（运行中可实时调节）", padding=8)
        self.avatar_fx = av
        ttk.Label(av, text="头部动作幅度:").grid(row=0, column=0, sticky="w")
        ttk.Scale(av, from_=0.0, to=2.0, variable=self.pose_gain_var, length=180,
                  command=lambda _v: self._schedule_settings_sync()).grid(row=0, column=1, sticky="w", padx=4)
        ttk.Label(av, text="表情/嘴型幅度:").grid(row=0, column=2, sticky="e", padx=(10, 2))
        ttk.Scale(av, from_=0.0, to=2.0, variable=self.exp_gain_var, length=180,
                  command=lambda _v: self._schedule_settings_sync()).grid(row=0, column=3, sticky="w")
        av_row = ttk.Frame(av)
        av_row.grid(row=1, column=0, columnspan=4, sticky="w", pady=(6, 2))
        ttk.Checkbutton(av_row, text="水平镜像", variable=self.mirror_var,
                        command=self._schedule_settings_sync).pack(side="left", padx=(0, 14))
        ttk.Checkbutton(av_row, text="跟随头部移动/远近", variable=self.translate_var,
                        command=self._schedule_settings_sync).pack(side="left", padx=(0, 14))
        ttk.Button(av_row, text="重新校准正脸", command=self._recalibrate).pack(side="left", padx=(0, 8))
        ttk.Button(av_row, text="重置默认", command=self._reset_settings).pack(side="left")
        ttk.Label(av, text="开始后请正视摄像头、闭上嘴，等状态变成「运行中」再说话；方向不对时点「重新校准正脸」。",
                  foreground="#666").grid(row=2, column=0, columnspan=4, sticky="w")

        fx = ttk.LabelFrame(self.root, text="3. 效果与画质参数（运行中可实时调节）", padding=8)
        self.swap_fx = fx

        ttk.Label(fx, text="画质增强:").grid(row=0, column=0, sticky="w")
        enh_cb = ttk.Combobox(
            fx,
            textvariable=self.enhancer_label_var,
            values=[label for label, _ in ENHANCER_OPTIONS],
            width=24,
            state="readonly",
        )
        enh_cb.grid(row=0, column=1, sticky="w", padx=4)
        enh_cb.bind("<<ComboboxSelected>>", lambda _e: self._schedule_settings_sync())

        ttk.Label(fx, text="增强强度:").grid(row=0, column=2, sticky="e", padx=(10, 2))
        ttk.Scale(
            fx,
            from_=0.0,
            to=1.0,
            variable=self.enhance_blend_var,
            length=150,
            command=lambda _v: self._schedule_settings_sync(),
        ).grid(row=0, column=3, sticky="w")

        ttk.Button(fx, text="重置默认", width=8, command=self._reset_settings).grid(row=0, column=4, padx=(8, 0))

        chk_row = ttk.Frame(fx)
        chk_row.grid(row=1, column=0, columnspan=5, sticky="w", pady=(6, 4))
        ttk.Checkbutton(
            chk_row, text="嘴部保留 (说话更自然)", variable=self.mouth_mask_var, command=self._schedule_settings_sync
        ).pack(side="left", padx=(0, 14))
        ttk.Checkbutton(
            chk_row, text="水平镜像翻转", variable=self.mirror_var, command=self._schedule_settings_sync
        ).pack(side="left", padx=(0, 14))
        ttk.Checkbutton(
            chk_row, text="多人换脸 (关闭则只换主脸)", variable=self.many_faces_var, command=self._schedule_settings_sync
        ).pack(side="left")

        ttk.Label(fx, text="磨皮美颜:").grid(row=2, column=0, sticky="w", pady=2)
        ttk.Scale(
            fx,
            from_=0.0,
            to=1.0,
            variable=self.beauty_var,
            length=180,
            command=lambda _v: self._schedule_settings_sync(),
        ).grid(row=2, column=1, sticky="w", padx=4)

        ttk.Label(fx, text="锐化:").grid(row=2, column=2, sticky="e", padx=(10, 2))
        ttk.Scale(
            fx,
            from_=0.0,
            to=1.0,
            variable=self.sharpness_var,
            length=180,
            command=lambda _v: self._schedule_settings_sync(),
        ).grid(row=2, column=3, columnspan=2, sticky="w")

        ttk.Label(fx, text="亮度:").grid(row=3, column=0, sticky="w", pady=2)
        ttk.Scale(
            fx,
            from_=-50,
            to=50,
            variable=self.brightness_var,
            length=180,
            command=lambda _v: self._schedule_settings_sync(),
        ).grid(row=3, column=1, sticky="w", padx=4)

        ttk.Label(fx, text="对比度:").grid(row=3, column=2, sticky="e", padx=(10, 2))
        ttk.Scale(
            fx,
            from_=0.5,
            to=1.5,
            variable=self.contrast_var,
            length=180,
            command=lambda _v: self._schedule_settings_sync(),
        ).grid(row=3, column=3, columnspan=2, sticky="w")

        ctrl = ttk.LabelFrame(self.root, text="4. 输出选项与控制", padding=8)
        ctrl.pack(fill="x", **pad)
        self.ctrl_frame = ctrl
        self._pad = pad

        ttk.Checkbutton(
            ctrl,
            text="同时输出为 Windows 本地虚拟摄像头（需 OBS 虚拟摄像头驱动或 UnityCapture）",
            variable=self.enable_vcam_var,
        ).pack(anchor="w")
        ttk.Checkbutton(
            ctrl,
            text="弹出本地预览窗口",
            variable=self.enable_preview_var,
        ).pack(anchor="w", pady=(2, 6))

        btn_row = ttk.Frame(ctrl)
        btn_row.pack(fill="x")
        self.start_btn = ttk.Button(btn_row, text="▶ Start 开始", command=self._on_start, width=20)
        self.start_btn.pack(side="left", padx=(0, 10))
        self.stop_btn = ttk.Button(btn_row, text="■ Stop 停止", command=self._on_stop, width=16, state="disabled")
        self.stop_btn.pack(side="left")

        obs = ttk.LabelFrame(self.root, text="5. OBS 数据流地址（OBS 添加「媒体源」直接拉流）", padding=8)
        obs.pack(fill="x", **pad)

        for idx, (label, var) in enumerate(
            [("RTSP (最低延迟):", self.rtsp_var), ("RTMP (通用兼容):", self.rtmp_var), ("SRT (抗抖动):", self.srt_var)]
        ):
            ttk.Label(obs, text=label, width=16).grid(row=idx, column=0, sticky="w", pady=2)
            ttk.Entry(obs, textvariable=var, width=52, state="readonly").grid(row=idx, column=1, padx=4, pady=2)
            ttk.Button(obs, text="复制", width=6, command=lambda v=var: self._copy(v.get())).grid(
                row=idx, column=2, padx=2, pady=2
            )

        st = ttk.LabelFrame(self.root, text="运行状态", padding=8)
        st.pack(fill="x", **pad)
        ttk.Label(st, textvariable=self.status_var).pack(anchor="w")
        ttk.Label(st, textvariable=self.vcam_status_var).pack(anchor="w", pady=(2, 0))

    def _collect_settings(self) -> dict:
        if self.server_mode == "avatar":
            return {
                "pose_gain": round(float(self.pose_gain_var.get()), 2),
                "exp_gain": round(float(self.exp_gain_var.get()), 2),
                "translate": bool(self.translate_var.get()),
                "mirror": bool(self.mirror_var.get()),
            }
        return {
            "enhancer": ENHANCER_LABEL_TO_KEY.get(self.enhancer_label_var.get(), "none"),
            "enhance_blend": round(float(self.enhance_blend_var.get()), 2),
            "mouth_mask": bool(self.mouth_mask_var.get()),
            "many_faces": bool(self.many_faces_var.get()),
            "mirror": bool(self.mirror_var.get()),
            "beauty": round(float(self.beauty_var.get()), 2),
            "sharpness": round(float(self.sharpness_var.get()), 2),
            "brightness": int(round(float(self.brightness_var.get()))),
            "contrast": round(float(self.contrast_var.get()), 2),
        }

    def _reset_settings(self) -> None:
        self.pose_gain_var.set(1.0)
        self.exp_gain_var.set(1.0)
        self.translate_var.set(True)
        self.enhancer_label_var.set(ENHANCER_OPTIONS[0][0])
        self.enhance_blend_var.set(0.7)
        self.mouth_mask_var.set(False)
        self.many_faces_var.set(False)
        self.mirror_var.set(False)
        self.beauty_var.set(0.0)
        self.sharpness_var.set(0.0)
        self.brightness_var.set(0)
        self.contrast_var.set(1.0)
        self._schedule_settings_sync()

    def _schedule_settings_sync(self) -> None:
        if not self.running:
            return
        if self._settings_timer is not None:
            self.root.after_cancel(self._settings_timer)
        self._settings_timer = self.root.after(150, self._push_settings_async)

    def _push_settings_async(self) -> None:
        self._settings_timer = None
        payload = self._collect_settings()

        def _send():
            try:
                requests.post(f"{self._base_url()}/api/settings", json=payload, timeout=5)
            except Exception:
                pass

        threading.Thread(target=_send, daemon=True).start()

    def _apply_mode(self, mode: str) -> None:
        self.server_mode = mode
        if mode == "avatar":
            self.swap_fx.pack_forget()
            self.avatar_fx.pack(fill="x", before=self.ctrl_frame, **self._pad)
            self.face_frame.configure(text="2. 数字人照片（可选：不选则用服务器上已有的数字人；运行中可切换）")
            self.face_hint.grid()
        else:
            self.avatar_fx.pack_forget()
            self.swap_fx.pack(fill="x", before=self.ctrl_frame, **self._pad)
            self.face_frame.configure(text="2. 选择换脸目标人物（支持运行中实时切换）")
            self.face_hint.grid_remove()

    def _detect_mode_async(self) -> None:
        url = self._base_url()

        def _probe():
            try:
                data = requests.get(f"{url}/api/health", timeout=4).json()
            except Exception:
                self.root.after(0, lambda: self.mode_var.set("模式: 无法连接服务器（请确认地址、服务已启动）"))
                return
            mode = data.get("mode", "swap")
            has_avatar = bool(data.get("has_avatar"))

            def _ui():
                if self.running:
                    return
                self.server_has_avatar = has_avatar
                self._apply_mode(mode)
                if mode == "avatar":
                    who = data.get("face_name") or "未设置"
                    self.mode_var.set(f"模式: 数字人（{data.get('hostname')}，当前数字人: {who}）")
                else:
                    self.mode_var.set(f"模式: 实时换脸（{data.get('hostname')}）")

            self.root.after(0, _ui)

        threading.Thread(target=_probe, daemon=True).start()

    def _recalibrate(self) -> None:
        if self.server_mode != "avatar":
            return

        def _send():
            try:
                requests.post(f"{self._base_url()}/api/recalibrate", timeout=5)
            except Exception:
                pass

        threading.Thread(target=_send, daemon=True).start()
        self.status_var.set("状态: 已请求重新校准，请正视摄像头并闭嘴")

    def _base_url(self) -> str:
        url = self.server_var.get().strip().rstrip("/")
        if not url.startswith("http://") and not url.startswith("https://"):
            url = "http://" + url
        return url

    def _copy(self, text: str) -> None:
        self.root.clipboard_clear()
        self.root.clipboard_append(text)
        self.status_var.set(f"状态: 已复制 {text}")

    def _test_connection(self) -> None:
        try:
            r = requests.get(f"{self._base_url()}/api/health", timeout=5)
            r.raise_for_status()
            data = r.json()
            kind = "数字人" if data.get("mode") == "avatar" else "实时换脸"
            messagebox.showinfo("连接成功", f"服务器已就绪（{kind}）\n主机: {data.get('hostname')}\n模型已加载: {data.get('model_loaded')}")
            self._detect_mode_async()
        except Exception as exc:
            messagebox.showerror("连接失败", f"无法连接到服务器:\n{exc}")

    def _choose_face(self) -> None:
        types = [("Image Files", "*.jpg *.jpeg *.png *.bmp *.webp"), ("All Files", "*.*")]
        if self.server_mode == "avatar":
            paths = list(filedialog.askopenfilenames(
                title="选择数字人照片（可多选：正脸 + 左/右侧脸）", filetypes=types))
        else:
            one = filedialog.askopenfilename(title="选择人物正面照片", filetypes=types)
            paths = [one] if one else []
        if not paths:
            return
        if len(paths) > MAX_ANGLES:
            messagebox.showwarning("照片太多", f"最多选 {MAX_ANGLES} 张角度照片，已只取前 {MAX_ANGLES} 张。")
            paths = paths[:MAX_ANGLES]
        self.face_paths = paths
        self.face_label_var.set(self._face_desc(paths))
        self._show_thumbs(paths)

        if self.running:
            threading.Thread(target=self._upload_face_silent, args=(paths,), daemon=True).start()

    @staticmethod
    def _face_desc(paths: list[str]) -> str:
        names = [Path(p).name for p in paths]
        if len(names) == 1:
            return names[0]
        text = f"{len(names)} 个角度: " + ", ".join(names)
        return text if len(text) <= 60 else text[:57] + "..."

    def _show_thumbs(self, paths: list[str]) -> None:
        """单张显示一个缩略图，多张横向拼成一条。"""
        try:
            h = 80
            thumbs = []
            for p in paths[:5]:
                img = Image.open(p).convert("RGB")
                img.thumbnail((h if len(paths) == 1 else 56, h))
                thumbs.append(img)
            strip = Image.new("RGB", (sum(t.width for t in thumbs) + 2 * (len(thumbs) - 1), h), (240, 240, 240))
            x = 0
            for t in thumbs:
                strip.paste(t, (x, (h - t.height) // 2))
                x += t.width + 2
            self.face_thumb = ImageTk.PhotoImage(strip)
            self.thumb_label.configure(image=self.face_thumb, text="", width=0)
        except Exception:
            pass

    def _upload_face_silent(self, paths: list[str]) -> None:
        try:
            info = self._upload_face(paths)
            self.root.after(0, lambda: self._report_face(info, hot=True))
        except Exception as exc:
            self.root.after(0, lambda msg=str(exc): messagebox.showerror("切换人物失败", msg))

    def _report_face(self, info: dict, hot: bool = False) -> None:
        sources = info.get("sources") or []
        name = info.get("face_name") or self._face_desc(self.face_paths)
        if len(sources) > 1:
            angles = " / ".join(f"{s['yaw']:+.0f}°" for s in sorted(sources, key=lambda s: s["yaw"]))
            msg = f"数字人 {name}，实测角度 {angles}，可转头约 ±{info.get('max_yaw', 0):.0f}°"
        else:
            msg = f"人物 -> {name}"
        self.status_var.set(("状态: 已热切换" if hot else "状态: 已上传") + msg)
        warnings = info.get("warnings") or []
        if warnings:
            messagebox.showwarning("照片提示", "\n".join(warnings))

    def _upload_face(self, paths: list[str]) -> dict:
        multi = self.server_mode == "avatar" and len(paths) > 1
        if not multi:
            paths = paths[:1]
        handles = [open(p, "rb") for p in paths]
        try:
            field = "files" if multi else "file"  # 单张仍用 file，兼容旧服务器和换脸服务器
            files = [(field, (Path(p).name, f, "application/octet-stream")) for p, f in zip(paths, handles)]
            r = requests.post(
                f"{self._base_url()}/api/face",
                files=files,
                timeout=90 + 30 * (len(paths) - 1),  # 数字人需要裁图并重建模型输入，每多一个角度再多等一点
            )
        finally:
            for f in handles:
                f.close()
        if r.status_code != 200:
            detail = r.json().get("detail", r.text) if r.headers.get("content-type", "").startswith("application/json") else r.text
            raise RuntimeError(detail)
        return r.json()

    def _on_start(self) -> None:
        if self.running:
            return
        if not FFMPEG_BIN:
            messagebox.showerror("缺少 FFmpeg", "未找到 ffmpeg。\n请确认客户端目录下存在 ffmpeg\\ffmpeg.exe（解压时不要漏掉 ffmpeg 文件夹）。")
            return
        self.face_paths = [p for p in self.face_paths if os.path.exists(p)]
        has_face = bool(self.face_paths)
        if not has_face and not (self.server_mode == "avatar" and self.server_has_avatar):
            messagebox.showwarning("未选择人物", "请先选择一张人物照片。")
            return

        w_str, h_str = self.res_var.get().split("x")
        width, height = int(w_str), int(h_str)
        fps = int(self.fps_var.get())
        cam_idx = int(self.cam_var.get())
        settings = self._collect_settings()

        self.start_btn.configure(state="disabled")
        self.status_var.set("状态: 正在上传人物照片并启动服务..." if has_face else "状态: 正在启动服务...")

        def _boot():
            try:
                if has_face:
                    face_info = self._upload_face(self.face_paths)
                    self.root.after(0, lambda: self._report_face(face_info))
                r = requests.post(
                    f"{self._base_url()}/api/start",
                    json={"width": width, "height": height, "fps": fps, "settings": settings},
                    timeout=20,
                )
                if r.status_code != 200:
                    try:
                        detail = r.json().get("detail", r.text)
                    except ValueError:
                        detail = r.text
                    raise RuntimeError(f"服务器返回 {r.status_code}: {detail}")
                data = r.json()
                urls = data["urls"]
                out = data.get("output") or {}
                out_w, out_h = int(out.get("width", width)), int(out.get("height", height))
            except requests.exceptions.ConnectionError:
                self.root.after(0, lambda: self._boot_failed(f"连不上服务器 {self._base_url()}，请确认地址正确、服务已启动。"))
                return
            except Exception as exc:
                self.root.after(0, lambda msg=str(exc): self._boot_failed(msg))
                return

            self.root.after(0, lambda: self._start_streams(urls, cam_idx, width, height, fps, out_w, out_h))

        threading.Thread(target=_boot, daemon=True).start()

    def _boot_failed(self, msg: str) -> None:
        self.start_btn.configure(state="normal")
        self.status_var.set(f"状态: 启动失败 - {msg}")
        messagebox.showerror("启动失败", msg)

    def _start_streams(self, urls: dict, cam_idx: int, width: int, height: int, fps: int,
                       out_w: Optional[int] = None, out_h: Optional[int] = None) -> None:
        self.rtsp_var.set(urls["obs_rtsp"])
        self.rtmp_var.set(urls["obs_rtmp"])
        self.srt_var.set(urls["obs_srt"])

        self.running = True
        self.stop_event.clear()
        self.stop_btn.configure(state="normal")
        self.status_var.set("状态: 正在推流本地摄像头到服务器...")

        self.push_thread = threading.Thread(
            target=self._push_camera_loop,
            args=(cam_idx, urls["ingest_rtsp"], width, height, fps),
            daemon=True,
        )
        self.push_thread.start()

        if self.enable_vcam_var.get() or self.enable_preview_var.get():
            self.pull_thread = threading.Thread(
                target=self._pull_vcam_loop,
                args=(urls["obs_rtsp"], out_w or width, out_h or height, fps),
                daemon=True,
            )
            self.pull_thread.start()
            if self.enable_preview_var.get():
                self._open_preview(out_w or width, out_h or height)
        else:
            self.vcam_status_var.set("虚拟摄像头: 已关闭（仅输出 OBS 流）")

        self._poll_status()

    # 预览窗口用 Tk 在主线程里画：macOS 不允许后台线程开 OpenCV 窗口（会直接让拉流线程出错退出）
    def _open_preview(self, w: int, h: int) -> None:
        self._close_preview()
        max_h = min(720, int(self.root.winfo_screenheight() * 0.8))
        scale = min(1.0, max_h / h, 900 / w)
        self._preview_size = (max(1, int(w * scale)), max(1, int(h * scale)))
        win = tk.Toplevel(self.root)
        win.title("DeepCam 预览（按 Stop 关闭）")
        win.geometry(f"{self._preview_size[0]}x{self._preview_size[1]}")
        win.protocol("WM_DELETE_WINDOW", lambda: self.enable_preview_var.set(False) or self._close_preview())
        label = ttk.Label(win, text="等待服务器画面...", anchor="center")
        label.pack(fill="both", expand=True)
        self._preview_win, self._preview_label = win, label
        self._preview_frame, self._preview_seq, self._preview_shown = None, 0, 0
        self.root.after(40, self._preview_tick)

    def _preview_tick(self) -> None:
        if self._preview_win is None or not self.running:
            return
        frame, seq = self._preview_frame, self._preview_seq
        if frame is not None and seq != self._preview_shown:
            self._preview_shown = seq
            rgb = cv2.cvtColor(cv2.resize(frame, self._preview_size, interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)
            self._preview_img = ImageTk.PhotoImage(Image.fromarray(rgb))
            self._preview_label.configure(image=self._preview_img, text="")
        self.root.after(40, self._preview_tick)

    def _close_preview(self) -> None:
        if self._preview_win is not None:
            try:
                self._preview_win.destroy()
            except tk.TclError:
                pass
        self._preview_win = self._preview_label = self._preview_img = None

    def _push_camera_loop(self, cam_idx: int, ingest_url: str, width: int, height: int, fps: int) -> None:
        backend = cv2.CAP_DSHOW if sys.platform.startswith("win") else cv2.CAP_ANY
        cap = cv2.VideoCapture(cam_idx, backend)
        if not cap.isOpened():
            self.root.after(0, lambda: messagebox.showerror("摄像头打开失败", f"无法打开本地摄像头编号 {cam_idx}"))
            self.root.after(0, self._on_stop)
            return

        cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        cap.set(cv2.CAP_PROP_FPS, fps)

        cmd = [
            FFMPEG_BIN,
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
            "libx264",
            "-preset",
            "ultrafast",
            "-tune",
            "zerolatency",
            "-b:v",
            "2500k",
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
            ingest_url,
        ]
        proc = subprocess.Popen(
            cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            bufsize=0,
            creationflags=CREATE_NO_WINDOW,
        )
        self.push_proc = proc

        period = 1.0 / max(1, fps)
        next_t = time.perf_counter()
        try:
            while not self.stop_event.is_set():
                ok, frame = cap.read()
                if not ok:
                    time.sleep(0.02)
                    continue
                now = time.perf_counter()
                if now < next_t:  # 摄像头比设定帧率快（常见 60 fps）时丢帧，省带宽和编码
                    continue
                next_t = max(next_t + period, now - period)
                if frame.shape[1] != width or frame.shape[0] != height:
                    frame = cv2.resize(frame, (width, height))
                if proc.poll() is not None:
                    break
                try:
                    proc.stdin.write(frame.tobytes())
                except BrokenPipeError:
                    break
        finally:
            cap.release()
            terminate_proc(proc)
            self.push_proc = None

    def _pull_vcam_loop(self, stream_url: str, width: int, height: int, fps: int) -> None:
        cam = None
        if self.enable_vcam_var.get():
            if pyvirtualcam is None:
                self.root.after(0, lambda: self.vcam_status_var.set("虚拟摄像头: 未安装 pyvirtualcam"))
            else:
                try:
                    cam = pyvirtualcam.Camera(
                        width=width,
                        height=height,
                        fps=fps,
                        fmt=pyvirtualcam.PixelFormat.BGR,
                    )
                    dev_name = cam.device
                    self.root.after(0, lambda: self.vcam_status_var.set(f"虚拟摄像头: 已启动 ({dev_name})"))
                except Exception as exc:
                    self.root.after(
                        0,
                        lambda e=str(exc): self.vcam_status_var.set(
                            f"虚拟摄像头启动失败（OBS 流仍可用）: {e}"
                        ),
                    )

        frame_bytes = width * height * 3
        show_preview = self.enable_preview_var.get()

        try:
            while not self.stop_event.is_set():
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
                    "-rtsp_transport",
                    "tcp",
                    "-i",
                    stream_url,
                    "-vf",
                    f"scale={width}:{height}",
                    # 原样输出收到的帧：流里帧率信息不准时，默认会疯狂复制帧（每秒几百帧），
                    # 读不过来导致服务器丢包、画面卡住不动
                    "-fps_mode",
                    "passthrough",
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
                self.pull_proc = proc
                try:
                    while not self.stop_event.is_set():
                        raw = read_exact(proc.stdout, frame_bytes)
                        if raw is None:
                            break
                        frame = np.frombuffer(raw, dtype=np.uint8).reshape((height, width, 3))
                        if cam is not None:
                            cam.send(frame)
                        if show_preview:
                            self._preview_frame = frame
                            self._preview_seq += 1
                finally:
                    terminate_proc(proc)
                    self.pull_proc = None

                if not self.stop_event.is_set():
                    time.sleep(0.8)
        finally:
            if cam is not None:
                cam.close()
            self.root.after(0, lambda: self.vcam_status_var.set("虚拟摄像头: 已停止"))

    def _poll_status(self) -> None:
        if not self.running:
            return

        def _fetch():
            try:
                r = requests.get(f"{self._base_url()}/api/status", timeout=3)
                if r.status_code == 200:
                    st = r.json().get("status", {})
                    if self.server_mode == "avatar":
                        text = self._avatar_status_text(st)
                        self.root.after(0, lambda: self.status_var.set(text))
                        return
                    state = st.get("state", "unknown")
                    fps = st.get("fps", 0.0)
                    face = st.get("face_name") or "-"
                    enh = st.get("settings", {}).get("enhancer", "none")
                    text = f"状态: {state} | 服务端帧率: {fps} fps | 人物: {face} | 增强: {enh}"
                    self.root.after(0, lambda: self.status_var.set(text))
            except Exception:
                pass

        threading.Thread(target=_fetch, daemon=True).start()
        self.root.after(2000, self._poll_status)

    @staticmethod
    def _avatar_status_text(st: dict) -> str:
        names = {
            "idle": "未运行",
            "waiting_input": "等待摄像头画面推流到服务器...",
            "calibrating": "请正视摄像头、闭上嘴（校准中）",
            "running": "运行中",
            "no_face": "画面里找不到人脸",
            "error": "出错",
        }
        state = st.get("state", "unknown")
        text = f"状态: {names.get(state, state)}"
        if state == "error" and st.get("error"):
            return f"{text} - {st['error']}"
        if state in ("running", "calibrating", "no_face"):
            text += f" | 数字人 {st.get('fps', 0)} fps（摄像头 {st.get('input_fps', 0)} fps）"
        return text + f" | 数字人: {st.get('face_name') or '-'}"

    def _on_stop(self) -> None:
        if not self.running:
            return
        self.running = False
        self.stop_event.set()
        terminate_proc(self.push_proc)
        terminate_proc(self.pull_proc)

        def _notify_stop():
            try:
                requests.post(f"{self._base_url()}/api/stop", timeout=5)
            except Exception:
                pass

        threading.Thread(target=_notify_stop, daemon=True).start()
        self._close_preview()
        self.start_btn.configure(state="normal")
        self.stop_btn.configure(state="disabled")
        self.status_var.set("状态: 已停止")

    def _on_close(self) -> None:
        self._on_stop()
        self.root.after(200, self.root.destroy)


def main() -> None:
    root = tk.Tk()
    DeepCamClientApp(root)
    root.mainloop()


if __name__ == "__main__":
    main()
