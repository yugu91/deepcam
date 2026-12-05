"""Real-time LivePortrait avatar engine with multi-angle source switching.

Per frame:
  webcam frame -> face crop (landmark tracking, full detection only when lost)
  -> LivePortrait motion extractor -> pose / expression RELATIVE to a neutral frame
  -> smoothing (One-Euro) + gain + clamp
  -> pick the source photo whose own yaw is closest to the target yaw (with hysteresis)
  -> warp + decode that source -> paste the 512px face back into the full avatar frame
  -> during a source switch, render old + new and cross-fade for `fade_ms`.

Each source only has to cover the residual (target yaw - its own yaw), which stays within
roughly +-20 deg when sources are ~35-40 deg apart; that is the range LivePortrait handles well.
"""
from __future__ import annotations

import json
import math
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import cv2
import numpy as np
import torch

from lp_bridge import crop_image, get_rotation_matrix, prepare_paste_back


# ----------------------------------------------------------------------------- smoothing
class OneEuro:
    """One-Euro filter over a numpy array (scalar or vector). Low lag on fast motion, smooth when still."""

    def __init__(self, min_cutoff: float = 1.0, beta: float = 0.05, d_cutoff: float = 1.0) -> None:
        self.min_cutoff, self.beta, self.d_cutoff = min_cutoff, beta, d_cutoff
        self.x: Optional[np.ndarray] = None
        self.dx: Optional[np.ndarray] = None
        self.t: Optional[float] = None

    @staticmethod
    def _alpha(cutoff, dt):
        tau = 1.0 / (2 * math.pi * cutoff)
        return 1.0 / (1.0 + tau / dt)

    def reset(self) -> None:
        self.x = self.dx = self.t = None

    def __call__(self, x: np.ndarray, t: float) -> np.ndarray:
        x = np.asarray(x, dtype=np.float32)
        if self.x is None:
            self.x, self.dx, self.t = x, np.zeros_like(x), t
            return x
        dt = max(t - self.t, 1e-3)
        dx = (x - self.x) / dt
        a_d = self._alpha(self.d_cutoff, dt)
        self.dx = a_d * dx + (1 - a_d) * self.dx
        cutoff = self.min_cutoff + self.beta * np.abs(self.dx)
        a = self._alpha(cutoff, dt)
        self.x = a * x + (1 - a) * self.x
        self.t = t
        return self.x


def soft_clip(x: float, limit: float) -> float:
    """Linear up to 60% of the limit, then eases into it (no hard wall the avatar slams into)."""
    knee = 0.6 * limit
    a = abs(x)
    if a <= knee:
        return x
    return math.copysign(knee + (limit - knee) * math.tanh((a - knee) / (limit - knee)), x)


def frontal_ratio(lmk203: np.ndarray) -> float:
    """Eye distance / eye-to-mouth distance from the 203-point landmarks.

    Roughly proportional to cos(yaw): it collapses as the head turns to profile, which is exactly
    where LivePortrait's own pose/expression estimates stop being reliable.
    """
    l_eye = lmk203[[0, 6, 12, 18]].mean(0)
    r_eye = lmk203[[24, 30, 36, 42]].mean(0)
    lip = (lmk203[48] + lmk203[66]) / 2
    return float(np.linalg.norm(l_eye - r_eye) / max(np.linalg.norm((l_eye + r_eye) / 2 - lip), 1e-3))


def smoothstep(e0: float, e1: float, x: float) -> float:
    t = min(max((x - e0) / (e1 - e0), 0.0), 1.0)
    return t * t * (3 - 2 * t)


# ----------------------------------------------------------------------------- data
@dataclass
class Source:
    label: str
    img_rgb: np.ndarray            # full avatar frame (H, W, 3) uint8
    f_s: torch.Tensor              # appearance feature volume
    x_c_s: torch.Tensor            # canonical keypoints
    x_s: torch.Tensor              # transformed source keypoints
    exp: torch.Tensor
    scale: torch.Tensor
    t: torch.Tensor
    pitch: float
    yaw: float
    roll: float
    lip_delta0: Optional[torch.Tensor]
    roi: tuple[int, int, int, int]  # x0, y0, x1, y1 of the paste-back region
    M_roi: np.ndarray               # 2x3 crop(512) -> ROI affine
    mask_roi: np.ndarray            # (h, w) float32 paste-back mask inside ROI
    inv_mask_roi: np.ndarray        # 1 - mask_roi


@dataclass
class Settings:
    pose_gain: float = 1.0          # multiply head rotation
    max_yaw: Optional[float] = None  # None = auto from sources
    max_pitch: float = 20.0
    max_roll: float = 20.0
    calib_max_yaw: float = 8.0      # neutral pose is only accepted when the head faces the camera
    calib_max_pitch: float = 15.0
    calib_max_roll: float = 10.0
    reliable_yaw: float = 35.0      # beyond this (geometric) yaw the model's estimates are blended out ...
    unreliable_yaw: float = 55.0    # ... and fully replaced by the last reliable pose/expression here
    exp_gain: float = 1.0           # multiply expression (mouth/eyes/brows)
    translate: bool = True          # follow head translation / scale
    switch_hysteresis: float = 6.0  # deg
    fade_ms: float = 200.0
    redetect_every: int = 10        # full face detection period (frames) while tracking
    pose_min_cutoff: float = 0.8
    pose_beta: float = 0.05
    exp_min_cutoff: float = 2.5     # lighter smoothing on expression so lips stay in sync
    exp_beta: float = 0.3


@dataclass
class FrameResult:
    image_rgb: np.ndarray
    source_label: str
    yaw: float
    tracked: bool
    timings: dict = field(default_factory=dict)


# ----------------------------------------------------------------------------- engine
class AvatarEngine:
    def __init__(self, wrapper, cropper, inf_cfg, crop_cfg, settings: Optional[Settings] = None,
                 render_size: Optional[tuple[int, int]] = None) -> None:
        """render_size=(w, h): resize the source photos to the output size once, so the per-frame
        paste-back works on the final frame instead of a 1080x1920 one that is downscaled afterwards
        (the face network sees a 256px crop either way, so this costs no detail)."""
        self.w = wrapper
        self.render_size = render_size
        self.cropper = cropper
        self.inf_cfg = inf_cfg
        self.crop_cfg = crop_cfg
        self.s = settings or Settings()
        self._auto_max_yaw = self.s.max_yaw is None  # re-derive it whenever a new set of photos is loaded
        self.device = wrapper.device
        self.sources: list[Source] = []
        self.front_idx = 0
        self.size: tuple[int, int] = (0, 0)  # (w, h)

        self._lmk: Optional[np.ndarray] = None
        self.last_driving_crop: Optional[np.ndarray] = None  # RGB 256x256, for the debug inset
        self.last_pose: Optional[np.ndarray] = None
        self._ratio0: Optional[float] = None      # frontal_ratio of the neutral frame
        self._held: Optional[tuple[np.ndarray, np.ndarray]] = None  # last reliable (pose, exp)
        self._yaw_sign = 1.0
        self.reliability = 1.0
        self._frames_since_detect = 0
        self._neutral: Optional[dict] = None
        self._pose_f = OneEuro(self.s.pose_min_cutoff, self.s.pose_beta)
        self._exp_f = OneEuro(self.s.exp_min_cutoff, self.s.exp_beta)
        self._cur = 0
        self._fade_from: Optional[int] = None
        self._fade_t0 = 0.0
        self._last: Optional[FrameResult] = None
        # (source index, weight) of the frame just rendered; used to blend per-source body mattes
        self.weights: list[tuple[int, float]] = [(0, 1.0)]

    # ------------------------------------------------------------------ sources
    def load_manifest(self, manifest_path: str | Path) -> None:
        manifest_path = Path(manifest_path)
        man = json.loads(manifest_path.read_text())
        imgs = []
        for entry in man["sources"]:
            bgr = cv2.imread(str(manifest_path.parent / entry["file"]), cv2.IMREAD_COLOR)
            if bgr is None:
                raise FileNotFoundError(manifest_path.parent / entry["file"])
            imgs.append((Path(entry["file"]).stem, cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)))
        self.load_images(imgs)

    def load_images(self, labelled: list[tuple[str, np.ndarray]]) -> None:
        if self.render_size is not None:
            rw, rh = self.render_size
            labelled = [(label, img if img.shape[1] == rw and img.shape[0] == rh
                         else cv2.resize(img, (rw, rh), interpolation=cv2.INTER_AREA))
                        for label, img in labelled]
        self.sources = [self._build_source(label, img) for label, img in labelled]
        h, w = self.sources[0].img_rgb.shape[:2]
        if any(s.img_rgb.shape[:2] != (h, w) for s in self.sources):
            raise ValueError("All source images must have the same size (run prepare_avatar.py).")
        self.size = (w, h)
        self.front_idx = int(np.argmin([abs(s.yaw) for s in self.sources]))
        self._cur = self.front_idx
        self._fade_from = None  # may point past the end of the new source list
        self.weights = [(self._cur, 1.0)]
        for s in sorted(self.sources, key=lambda s: s.yaw):
            print(f"  source {s.label:28s} yaw={s.yaw:+6.1f} pitch={s.pitch:+6.1f} roll={s.roll:+6.1f}")
        if self._auto_max_yaw:
            # a single photo should not be pushed past ~25 deg; with side photos allow their yaw + 20
            span = max(abs(s.yaw - self.sources[self.front_idx].yaw) for s in self.sources)
            self.s.max_yaw = 25.0 if span < 10 else span + 20.0
        print(f"  max yaw {self.s.max_yaw:.0f} deg, front = {self.sources[self.front_idx].label}")

    @torch.no_grad()
    def _build_source(self, label: str, img_rgb: np.ndarray) -> Source:
        info = self.cropper.crop_source_image(img_rgb, self.crop_cfg)
        if info is None:
            raise ValueError(f"No face in source '{label}'")
        I_s = self.w.prepare_source(info["img_crop_256x256"])
        kp = self.w.get_kp_info(I_s)
        f_s = self.w.extract_feature_3d(I_s)
        x_s = self.w.transform_keypoint(kp)

        lip_delta0 = None
        if self.inf_cfg.flag_normalize_lip and info.get("lmk_crop") is not None:
            ratio = self.w.calc_combined_lip_ratio([0.0], info["lmk_crop"])
            if ratio[0][0] >= self.inf_cfg.lip_normalize_threshold:
                lip_delta0 = self.w.retarget_lip(x_s, ratio)

        H, W = img_rgb.shape[:2]
        mask_full = prepare_paste_back(self.inf_cfg.mask_crop, info["M_c2o"], dsize=(W, H))
        ys, xs = np.where(mask_full[..., 0] > 1e-3)
        pad = 8
        x0, y0 = max(int(xs.min()) - pad, 0), max(int(ys.min()) - pad, 0)
        x1, y1 = min(int(xs.max()) + pad + 1, W), min(int(ys.max()) + pad + 1, H)
        T = np.array([[1, 0, -x0], [0, 1, -y0], [0, 0, 1]], dtype=np.float64)
        M_roi = (T @ info["M_c2o"])[:2].astype(np.float32)

        return Source(
            label=label, img_rgb=img_rgb, f_s=f_s, x_c_s=kp["kp"], x_s=x_s,
            exp=kp["exp"], scale=kp["scale"], t=kp["t"],
            pitch=float(kp["pitch"].item()), yaw=float(kp["yaw"].item()), roll=float(kp["roll"].item()),
            lip_delta0=lip_delta0, roi=(x0, y0, x1, y1), M_roi=M_roi,
            mask_roi=np.ascontiguousarray(mask_full[y0:y1, x0:x1, 0], dtype=np.float32),
            inv_mask_roi=np.ascontiguousarray(1.0 - mask_full[y0:y1, x0:x1, 0], dtype=np.float32),
        )

    @property
    def head_roi(self) -> tuple[int, int, int, int]:
        """Union of all sources' paste-back regions (where pixels can change)."""
        rs = np.array([s.roi for s in self.sources])
        return int(rs[:, 0].min()), int(rs[:, 1].min()), int(rs[:, 2].max()), int(rs[:, 3].max())

    # ------------------------------------------------------------------ driving
    def recalibrate(self) -> None:
        """Use the next tracked frame as the neutral (straight-ahead, mouth closed) pose."""
        self._neutral = None
        self._ratio0 = None
        self._held = None
        self._pose_f.reset()
        self._exp_f.reset()

    @staticmethod
    def _lmk_box(lmk: np.ndarray) -> np.ndarray:
        return np.array([*lmk.min(0), *lmk.max(0)], dtype=np.float32)

    def _detect(self, frame_rgb: np.ndarray) -> Optional[np.ndarray]:
        faces = self.cropper.face_analysis_wrapper.get(
            np.ascontiguousarray(frame_rgb[..., ::-1]), flag_do_landmark_2d_106=True, direction="large-small"
        )
        if not faces:
            return None
        return self.cropper.human_landmark_runner.run(frame_rgb, faces[0].landmark_2d_106)

    def _track(self, frame_rgb: np.ndarray) -> Optional[np.ndarray]:
        """Return the 256x256 driving crop, or None when no face.

        Landmarks are refined from the previous frame's landmarks (cheap); a full detection runs
        every `redetect_every` frames, when tracking is lost, or when the tracked box jumps/resizes
        implausibly (tracking drift is what produces melted faces).
        """
        lmk = None
        if self._lmk is not None and self._frames_since_detect < self.s.redetect_every:
            try:
                cand = self.cropper.human_landmark_runner.run(frame_rgb, self._lmk)
                a, b = self._lmk_box(self._lmk), self._lmk_box(cand)
                wa, wb = a[2] - a[0], b[2] - b[0]
                shift = np.abs((a[:2] + a[2:]) / 2 - (b[:2] + b[2:]) / 2).max()
                if 0.8 < wb / max(wa, 1e-3) < 1.25 and shift < 0.25 * wa:
                    lmk = cand
                    self._frames_since_detect += 1
            except Exception:
                lmk = None
        if lmk is None:
            lmk = self._detect(frame_rgb)
            self._frames_since_detect = 0
            if lmk is None:
                self._lmk = None
                return None
        self._lmk = lmk
        crop = crop_image(
            frame_rgb, lmk, dsize=256,
            scale=self.crop_cfg.scale_crop_driving_video,
            vy_ratio=self.crop_cfg.vy_ratio_crop_driving_video,
            flag_do_rot=False,
        )
        self.last_driving_crop = crop["img_crop"]
        return crop["img_crop"]

    def _choose_source(self, target_yaw: float, now: float) -> None:
        dist = [abs(target_yaw - s.yaw) for s in self.sources]
        best = int(np.argmin(dist))
        if best != self._cur and dist[best] < dist[self._cur] - self.s.switch_hysteresis:
            self._fade_from, self._fade_t0, self._cur = self._cur, now, best

    @torch.no_grad()
    def _render(self, src: Source, pitch: float, yaw: float, roll: float,
                exp_delta: torch.Tensor, t_delta: torch.Tensor, scale_ratio: float) -> np.ndarray:
        dev = self.device
        R = get_rotation_matrix(
            torch.tensor([[pitch]], device=dev), torch.tensor([[yaw]], device=dev), torch.tensor([[roll]], device=dev)
        )
        delta = src.exp + exp_delta
        scale = src.scale * scale_ratio
        t = src.t + t_delta
        t[..., 2] = 0
        x_d = scale * (src.x_c_s @ R + delta) + t
        x_d = self.w.stitching(src.x_s, x_d)
        if src.lip_delta0 is not None:
            x_d = x_d + src.lip_delta0
        out = self.w.warp_decode(src.f_s, src.x_s, x_d)
        return self._paste(src, self.w.parse_output(out["out"])[0])  # 512x512 RGB

    @staticmethod
    def _paste(src: Source, face: np.ndarray) -> np.ndarray:
        x0, y0, x1, y1 = src.roi
        warped = cv2.warpAffine(face, src.M_roi, (x1 - x0, y1 - y0), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        frame = src.img_rgb.copy()
        frame[y0:y1, x0:x1] = cv2.blendLinear(warped, frame[y0:y1, x0:x1], src.mask_roi, src.inv_mask_roi)
        return frame

    @torch.no_grad()
    def process(self, frame_bgr: np.ndarray) -> FrameResult:
        t0 = time.perf_counter()
        frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        drv = self._track(frame_rgb)
        t1 = time.perf_counter()
        if drv is None:
            if self._last is not None:
                return FrameResult(self._last.image_rgb, self._last.source_label, self._last.yaw, False)
            src = self.sources[self._cur]
            return FrameResult(src.img_rgb, src.label, src.yaw, False)

        kp = self.w.get_kp_info(self.w.prepare_source(drv))
        if self._neutral is None:
            # Only calibrate on a frame where the user actually faces the camera; a neutral taken
            # from a profile frame makes every later frame look like a large head turn.
            ap, ay, ar = (abs(kp[k].item()) for k in ("pitch", "yaw", "roll"))
            if ay > self.s.calib_max_yaw or ap > self.s.calib_max_pitch or ar > self.s.calib_max_roll:
                src = self.sources[self._cur]
                return FrameResult(src.img_rgb, "LOOK AT CAMERA", kp["yaw"].item(), False)
            self._neutral = {k: v.clone() for k, v in kp.items() if isinstance(v, torch.Tensor)}
            print(f"  neutral pose captured (yaw {kp['yaw'].item():+.0f}, pitch {kp['pitch'].item():+.0f})")
        n = self._neutral
        now = time.perf_counter()

        raw_pose = np.array([
            kp["pitch"].item() - n["pitch"].item(),
            kp["yaw"].item() - n["yaw"].item(),
            kp["roll"].item() - n["roll"].item(),
            *(kp["t"] - n["t"])[0, :2].cpu().numpy(),
            kp["scale"].item() / n["scale"].item(),
        ], dtype=np.float32)
        raw_exp = (kp["exp"] - n["exp"]).cpu().numpy()

        # Near profile the motion extractor under-reads yaw and hallucinates pitch/roll/expression.
        # Measure yaw from landmark geometry instead and hold the last reliable pose/expression.
        ratio = frontal_ratio(self._lmk)
        if self._ratio0 is None:
            self._ratio0 = ratio
        yaw_geo = math.degrees(math.acos(min(ratio / self._ratio0, 1.0)))
        if abs(raw_pose[1]) > 3:
            self._yaw_sign = math.copysign(1.0, raw_pose[1])
        w = 1.0 - smoothstep(self.s.reliable_yaw, self.s.unreliable_yaw, yaw_geo)
        self.reliability = w
        if w > 0.95 or self._held is None:
            self._held = (raw_pose.copy(), raw_exp.copy())
        if w < 1.0:
            held_pose, held_exp = self._held
            yaw = raw_pose[1]
            raw_pose = w * raw_pose + (1 - w) * held_pose
            # yaw keeps following the head: the larger of the model's and the geometric estimate
            raw_pose[1] = self._yaw_sign * max(abs(yaw), yaw_geo)
            raw_exp = w * raw_exp + (1 - w) * held_exp

        pose = self._pose_f(raw_pose, now)
        self.last_pose = pose
        exp_delta_np = self._exp_f(raw_exp, now)

        s = self.s
        d_pitch = soft_clip(float(pose[0] * s.pose_gain), s.max_pitch)
        d_yaw = soft_clip(float(pose[1] * s.pose_gain), s.max_yaw)
        d_roll = soft_clip(float(pose[2] * s.pose_gain), s.max_roll)
        exp_delta = torch.from_numpy(exp_delta_np * s.exp_gain).to(self.device)
        if s.translate:
            t_delta = torch.zeros(1, 3, device=self.device)
            t_delta[0, :2] = torch.from_numpy(np.clip(pose[3:5], -0.15, 0.15))
            scale_ratio = float(np.clip(pose[5], 0.85, 1.15))
        else:
            t_delta, scale_ratio = torch.zeros(1, 3, device=self.device), 1.0

        front = self.sources[self.front_idx]
        target_yaw = front.yaw + d_yaw
        self._choose_source(target_yaw, now)

        def render(idx: int) -> np.ndarray:
            src = self.sources[idx]
            return self._render(src, src.pitch + d_pitch, target_yaw, src.roll + d_roll, exp_delta, t_delta, scale_ratio)

        img = render(self._cur)
        self.weights = [(self._cur, 1.0)]
        if self._fade_from is not None:
            a = (now - self._fade_t0) * 1000.0 / max(s.fade_ms, 1.0)
            if a >= 1.0:
                self._fade_from = None
            else:
                old = render(self._fade_from)
                img = cv2.addWeighted(img, float(a), old, float(1 - a), 0.0)
                self.weights = [(self._cur, float(a)), (self._fade_from, float(1 - a))]
        t2 = time.perf_counter()

        res = FrameResult(img, self.sources[self._cur].label, target_yaw, True,
                          {"track_ms": (t1 - t0) * 1e3, "render_ms": (t2 - t1) * 1e3})
        self._last = res
        return res
