"""Per-stage timing of the avatar engine (run on the Mac that serves the avatar).

    .venv/bin/python bench_engine.py [manifest.json] [driving.jpg]

The driving frame defaults to the front source photo (any photo with a face works), shrunk to a
640x480-ish webcam size. Every stage is timed with an MPS synchronize so the GPU work is counted
where it happens, not where the next .item() happens to wait for it.
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch

import lp_bridge
from engine import AvatarEngine, Settings

AVATAR_DIR = Path(__file__).resolve().parent
N = 40
RENDER_SIZE = (720, 1280)  # what avatar_server streams


def frame_size(src):
    return f"{src.img_rgb.shape[1]}x{src.img_rgb.shape[0]}"


def sync():
    if torch.backends.mps.is_available():
        torch.mps.synchronize()


def timeit(name, fn, n=N, results=None):
    for _ in range(3):
        fn()
    sync()
    t = time.perf_counter()
    for _ in range(n):
        out = fn()
    sync()
    ms = (time.perf_counter() - t) * 1e3 / n
    print(f"  {name:32s} {ms:7.1f} ms")
    if results is not None:
        results[name] = ms
    return out


def main() -> None:
    manifest = Path(sys.argv[1]) if len(sys.argv) > 1 else AVATAR_DIR / "assets/prepared/default/manifest.json"
    wrapper, cropper, inf_cfg, crop_cfg = lp_bridge.build_models()
    eng = AvatarEngine(wrapper, cropper, inf_cfg, crop_cfg, Settings(), render_size=RENDER_SIZE)
    eng.load_manifest(manifest)

    if len(sys.argv) > 2:
        drv_bgr = cv2.imread(sys.argv[2])
    else:
        drv_bgr = cv2.cvtColor(eng.sources[eng.front_idx].img_rgb, cv2.COLOR_RGB2BGR)
    h, w = drv_bgr.shape[:2]
    k = 480 / h
    drv_bgr = cv2.resize(drv_bgr, (int(w * k) // 2 * 2, 480), interpolation=cv2.INTER_AREA)
    if drv_bgr.shape[1] < 640:  # pad to 640x480 like a webcam
        pad = 640 - drv_bgr.shape[1]
        drv_bgr = cv2.copyMakeBorder(drv_bgr, 0, 0, pad // 2, pad - pad // 2, cv2.BORDER_CONSTANT)
    rgb = cv2.cvtColor(drv_bgr, cv2.COLOR_BGR2RGB)

    print("stages:")
    lmk = timeit("detect (insightface + lmk)", lambda: eng._detect(rgb))
    timeit("landmark refine (tracking)", lambda: cropper.human_landmark_runner.run(rgb, lmk))
    eng._lmk = lmk
    eng._frames_since_detect = 0
    eng.s.redetect_every = 10 ** 9
    drv = timeit("_track (steady state)", lambda: eng._track(rgb))
    I = timeit("prepare_source", lambda: wrapper.prepare_source(drv))
    kp = timeit("motion extractor get_kp_info", lambda: wrapper.get_kp_info(I))

    src = eng.sources[eng.front_idx]
    R = lp_bridge.get_rotation_matrix(*(torch.tensor([[v]], device=eng.device) for v in (src.pitch, src.yaw, src.roll)))
    x_d = src.scale * (src.x_c_s @ R + src.exp) + src.t
    x_d = timeit("stitching", lambda: wrapper.stitching(src.x_s, x_d))
    out = timeit("warp_decode", lambda: wrapper.warp_decode(src.f_s, src.x_s, x_d))
    timeit("  warping_module only", lambda: wrapper.warping_module(src.f_s, kp_source=src.x_s, kp_driving=x_d))
    feat = wrapper.warping_module(src.f_s, kp_source=src.x_s, kp_driving=x_d)["out"]
    timeit("  spade_generator only", lambda: wrapper.spade_generator(feature=feat))
    face = timeit("parse_output (GPU->CPU)", lambda: wrapper.parse_output(out["out"])[0])

    frame = timeit(f"paste back at {frame_size(src)}", lambda: eng._paste(src, face))

    eng.recalibrate()
    eng._lmk = lmk
    print("end to end:")
    res = timeit("engine.process", lambda: eng.process(drv_bgr), n=60)
    cv2.imwrite("/tmp/bench_out.png", cv2.cvtColor(res.image_rgb, cv2.COLOR_RGB2BGR))
    acc = {}
    for _ in range(30):
        for k, v in eng.process(drv_bgr).timings.items():
            acc[k] = acc.get(k, 0.0) + v / 30
    print("  process timings", {k: round(v, 1) for k, v in acc.items()}, "redetects", eng._frames_since_detect)


if __name__ == "__main__":
    main()
