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


def build_models(force_cpu: bool = False) -> tuple[LivePortraitWrapper, Cropper, InferenceConfig, CropConfig]:
    inf_cfg = InferenceConfig()
    inf_cfg.flag_force_cpu = force_cpu
    crop_cfg = CropConfig()
    crop_cfg.flag_force_cpu = force_cpu
    wrapper = LivePortraitWrapper(inference_cfg=inf_cfg)
    cropper = Cropper(crop_cfg=crop_cfg, flag_force_cpu=force_cpu)
    return wrapper, cropper, inf_cfg, crop_cfg
