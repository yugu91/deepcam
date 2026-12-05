"""Import shim for the vendored LivePortrait checkout (avatar/third_party/LivePortrait).

LivePortrait is not a pip package; its code lives under a top-level `src` package.
Import everything LivePortrait-related through this module so the path setup and the
MPS fallback flag happen exactly once, before torch is imported.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

# 5-D grid_sample (LivePortrait's warping module) is not implemented on every MPS
# version; let PyTorch fall back to CPU for that op instead of crashing.
os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

AVATAR_DIR = Path(__file__).resolve().parent
LP_ROOT = Path(os.environ.get("LIVEPORTRAIT_ROOT", AVATAR_DIR / "third_party" / "LivePortrait"))

if not (LP_ROOT / "src" / "live_portrait_wrapper.py").exists():
    raise SystemExit(
        f"LivePortrait not found at {LP_ROOT}. Run avatar/setup.sh first "
        "(or set LIVEPORTRAIT_ROOT)."
    )
if str(LP_ROOT) not in sys.path:
    sys.path.insert(0, str(LP_ROOT))

from src.config.crop_config import CropConfig  # noqa: E402
from src.config.inference_config import InferenceConfig  # noqa: E402
from src.live_portrait_wrapper import LivePortraitWrapper  # noqa: E402
from src.utils.camera import get_rotation_matrix  # noqa: E402
from src.utils.crop import crop_image, prepare_paste_back  # noqa: E402
from src.utils.cropper import Cropper  # noqa: E402

__all__ = [
    "CropConfig",
    "Cropper",
    "InferenceConfig",
    "LivePortraitWrapper",
    "LP_ROOT",
    "crop_image",
    "get_rotation_matrix",
    "prepare_paste_back",
]


import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn as nn  # noqa: E402
import torch.nn.functional as F  # noqa: E402


class Conv3dAs2d(nn.Module):
    """A Conv3d computed as kd stacked Conv2d calls (depth folded into batch).

    Mathematically identical to the wrapped Conv3d. MPS has a very slow kernel for the 7x7x7
    Conv3d in LivePortrait's dense-motion network (~460-670 ms on an M5 Max); this form takes
    ~60 ms in fp32 and ~25 ms in fp16.
    """

    def __init__(self, conv: nn.Conv3d) -> None:
        super().__init__()
        assert conv.stride == (1, 1, 1) and conv.dilation == (1, 1, 1) and conv.groups == 1
        self.kd, self.pd, self.phw = conv.kernel_size[0], conv.padding[0], conv.padding[1:]
        self.weight = nn.Parameter(conv.weight.detach().clone(), requires_grad=False)
        self.bias = None if conv.bias is None else nn.Parameter(conv.bias.detach().clone(), requires_grad=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, C, D, H, W = x.shape
        xp = F.pad(x, (0, 0, 0, 0, self.pd, self.pd))
        out = None
        for k in range(self.kd):
            s = xp[:, :, k : k + D].permute(0, 2, 1, 3, 4).reshape(B * D, C, H, W)
            y = F.conv2d(s, self.weight[:, :, k], None, padding=self.phw)
            out = y if out is None else out + y
        out = out.view(B, D, -1, H, W).permute(0, 2, 1, 3, 4)
        if self.bias is not None:
            out = out + self.bias.view(1, -1, 1, 1, 1)
        return out.contiguous()


def optimize_for_mps(wrapper: LivePortraitWrapper, half: bool = True) -> None:
    """Swap the slow Conv3d and optionally run warping + decoder in fp16 on MPS."""
    if wrapper.device != "mps":
        return
    dm = wrapper.warping_module.dense_motion_network
    if isinstance(dm.mask, nn.Conv3d):
        dm.mask = Conv3dAs2d(dm.mask).to(wrapper.device)
    if not half:
        return
    wrapper.warping_module.half()
    wrapper.spade_generator.half()
    orig_warp, orig_spade = wrapper.warping_module, wrapper.spade_generator

    class _Half(nn.Module):
        """Cast float inputs to fp16 and outputs back to fp32 so callers stay unchanged."""

        def __init__(self, m: nn.Module) -> None:
            super().__init__()
            self.m = m

        def forward(self, *args, **kwargs):
            cast = lambda v: v.half() if isinstance(v, torch.Tensor) and v.is_floating_point() else v
            out = self.m(*[cast(a) for a in args], **{k: cast(v) for k, v in kwargs.items()})
            if isinstance(out, dict):
                return {k: v.float() if isinstance(v, torch.Tensor) else v for k, v in out.items()}
            return out.float()

    wrapper.warping_module = _Half(orig_warp)
    wrapper.spade_generator = _Half(orig_spade)


# CPUAndGPU, not ALL: with the Neural Engine allowed, CoreML intermittently slows the PyTorch MPS
# render that follows it by 2x (63 -> 130 ms per frame on an M5 Max, measured over 25 s runs).
_COREML_MLPROGRAM = ("CoreMLExecutionProvider", {"ModelFormat": "MLProgram", "MLComputeUnits": "CPUAndGPU"})


def _coreml_session(old, feeds: dict, used: int, tol: float):
    """Same ONNX model as `old`, on CoreML in MLProgram format; `old` if that fails or if output
    `used` (the one the caller reads) disagrees by more than `tol`.

    onnxruntime's default CoreML setting (NeuralNetwork format) splits the 203-point landmark model
    into 20 partitions and takes ~35 ms per call on an M5 Max; MLProgram runs it whole in ~3 ms.
    """
    import onnxruntime as ort

    path = old._model_path
    try:
        new = ort.InferenceSession(path, providers=[_COREML_MLPROGRAM, "CPUExecutionProvider"])
        err = float(np.abs(old.run(None, feeds)[used] - new.run(None, feeds)[used]).max())
    except Exception as exc:  # unsupported op / CoreML compile failure: keep the working session
        print(f"  CoreML MLProgram unavailable for {Path(path).name}: {type(exc).__name__}", flush=True)
        return old
    if err > tol:
        print(f"  CoreML MLProgram output of {Path(path).name} off by {err:.4f}; keeping the old session", flush=True)
        return old
    return new


def optimize_cropper(cropper: Cropper) -> None:
    """Move the per-frame landmark models to CoreML MLProgram (the face detector stays on CPU:
    RetinaFace fails CoreML shape inference)."""
    import onnxruntime as ort

    if "CoreMLExecutionProvider" not in ort.get_available_providers():
        return
    rng = np.random.default_rng(0)
    lr = cropper.human_landmark_runner
    # output 2 = 203 landmarks in [0, 1] of the 224 crop: 2e-3 is under half a pixel
    lr.session = _coreml_session(lr.session, {"input": rng.random((1, 3, 224, 224), dtype=np.float32)}, used=2, tol=2e-3)
    lm106 = cropper.face_analysis_wrapper.models.get("landmark_2d_106")
    if lm106 is not None:
        shape = [1, 3, *lm106.input_size[::-1]]
        # output 0 = 106 landmarks in [-1, 1] of the 192 crop
        lm106.session = _coreml_session(lm106.session, {lm106.input_name: rng.random(shape, dtype=np.float32) * 2 - 1},
                                        used=0, tol=5e-3)


def build_models(force_cpu: bool = False, half: bool = True) -> tuple[LivePortraitWrapper, Cropper, InferenceConfig, CropConfig]:
    inf_cfg = InferenceConfig()
    inf_cfg.flag_force_cpu = force_cpu
    crop_cfg = CropConfig()
    crop_cfg.flag_force_cpu = force_cpu
    wrapper = LivePortraitWrapper(inference_cfg=inf_cfg)
    optimize_for_mps(wrapper, half=half)
    cropper = Cropper(crop_cfg=crop_cfg, flag_force_cpu=force_cpu)
    if not force_cpu:
        optimize_cropper(cropper)
    return wrapper, cropper, inf_cfg, crop_cfg
