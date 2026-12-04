"""Background replacement for the avatar frame.

The body never moves, so its matte is computed once per source photo (RobustVideoMatting run
on the still until its recurrent state settles). Only the head region changes per frame, so
RVM runs every frame on that ROI only and is feathered into the static body matte.
"""
from __future__ import annotations

from pathlib import Path
from typing import Optional

import cv2
import numpy as np
import torch

VIDEO_EXT = {".mp4", ".mov", ".mkv", ".webm", ".avi", ".m4v"}


class Background:
    """Solid colour ('#00ff00'), image, or looping video, resized to cover (w, h). Returns RGB uint8."""

    def __init__(self, spec: str, size: tuple[int, int]) -> None:
        self.w, self.h = size
        self.cap: Optional[cv2.VideoCapture] = None
        self.still: Optional[np.ndarray] = None
        if spec.startswith("#") and len(spec) == 7:
            rgb = tuple(int(spec[i : i + 2], 16) for i in (1, 3, 5))
            self.still = np.full((self.h, self.w, 3), rgb, dtype=np.uint8)
        elif Path(spec).suffix.lower() in VIDEO_EXT:
            self.cap = cv2.VideoCapture(spec)
            if not self.cap.isOpened():
                raise FileNotFoundError(spec)
        else:
            bgr = cv2.imread(spec, cv2.IMREAD_COLOR)
            if bgr is None:
                raise FileNotFoundError(spec)
            self.still = self._cover(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))

    def _cover(self, img: np.ndarray) -> np.ndarray:
        h, w = img.shape[:2]
        k = max(self.w / w, self.h / h)
        img = cv2.resize(img, (int(round(w * k)), int(round(h * k))), interpolation=cv2.INTER_AREA)
        y0, x0 = (img.shape[0] - self.h) // 2, (img.shape[1] - self.w) // 2
        return img[y0 : y0 + self.h, x0 : x0 + self.w]

    def frame(self) -> np.ndarray:
        if self.still is not None:
            return self.still
        ok, bgr = self.cap.read()
        if not ok:
            self.cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            ok, bgr = self.cap.read()
        return self._cover(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))


class RVMMatter:
    def __init__(self, device: str, variant: str = "mobilenetv3", downsample: float = 0.5) -> None:
        self.device = device
        self.model = torch.hub.load("PeterL1n/RobustVideoMatting", variant, trust_repo=True).eval().to(device)
        self.downsample = downsample
        self.rec = [None] * 4

    def reset(self) -> None:
        self.rec = [None] * 4

    @torch.no_grad()
    def __call__(self, rgb: np.ndarray, downsample: Optional[float] = None) -> np.ndarray:
        x = torch.from_numpy(rgb).to(self.device).permute(2, 0, 1)[None].float() / 255.0
        _, pha, *self.rec = self.model(x, *self.rec, downsample_ratio=downsample or self.downsample)
        return pha[0, 0].float().cpu().numpy()

    def still(self, rgb: np.ndarray, iters: int = 6) -> np.ndarray:
        """Matte a still image: feed it a few times so the recurrent state converges."""
        self.reset()
        ds = min(1.0, 512 / max(rgb.shape[:2]))
        for _ in range(iters):
            pha = self(rgb, downsample=ds)
        self.reset()
        return pha


class Compositor:
    def __init__(self, engine, background: Background, device: str, downsample: float = 0.5) -> None:
        self.engine = engine
        self.bg = background
        self.matter = RVMMatter(device, downsample=downsample)
        print("  computing body mattes ...")
        self.body = [self.matter.still(s.img_rgb) for s in engine.sources]

        x0, y0, x1, y1 = engine.head_roi
        h, w = engine.sources[0].img_rgb.shape[:2]
        mx, my = int((x1 - x0) * 0.08), int((y1 - y0) * 0.08)  # room for head motion + feather
        self.roi = (max(x0 - mx, 0), max(y0 - my, 0), min(x1 + mx, w), min(y1 + my, h))
        rx0, ry0, rx1, ry1 = self.roi
        feather = np.zeros((ry1 - ry0, rx1 - rx0), np.float32)
        b = max(8, int(min(feather.shape) * 0.06))
        feather[b:-b, b:-b] = 1.0
        self.feather = cv2.GaussianBlur(feather, (0, 0), b / 2)

    def __call__(self, img_rgb: np.ndarray, weights: list[tuple[int, float]]) -> np.ndarray:
        alpha = sum(self.body[i] * w for i, w in weights) if len(weights) > 1 else self.body[weights[0][0]].copy()
        rx0, ry0, rx1, ry1 = self.roi
        head = self.matter(np.ascontiguousarray(img_rgb[ry0:ry1, rx0:rx1]))
        alpha[ry0:ry1, rx0:rx1] = self.feather * head + (1 - self.feather) * alpha[ry0:ry1, rx0:rx1]
        a = alpha[..., None]
        return (img_rgb * a + self.bg.frame() * (1 - a)).astype(np.uint8)
