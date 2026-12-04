"""Prepare avatar source photos for live driving.

Takes one frontal photo (required) plus optional extra-angle photos of the same person,
crops every image with the SAME 9:16 bust rectangle (computed from the frontal face) so the
body stays put when the engine switches angles, upscales to the output size and writes a
manifest the live engine reads. Each image's head yaw is measured by LivePortrait and stored
for information; the engine re-measures at load time.

    python prepare_avatar.py --front assets/source/front.jpeg \
        --extra assets/source/left40.png assets/source/right40.png \
                assets/source/left70.png assets/source/right70.png \
        --out assets/prepared/default
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from lp_bridge import build_models


def detect_face_bbox(cropper, img_rgb: np.ndarray) -> np.ndarray:
    faces = cropper.face_analysis_wrapper.get(
        cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR), flag_do_landmark_2d_106=True, direction="large-small"
    )
    if not faces:
        raise SystemExit("No face detected in the frontal image.")
    return faces[0].bbox[:4]


def bust_rect(bbox: np.ndarray, img_w: int, img_h: int, bust: float, face_top: float, aspect: float) -> tuple[int, int, int, int]:
    """9:16 crop centred on the face. `bust` = crop width / face width; `face_top` = face centre y as fraction of crop height."""
    x1, y1, x2, y2 = bbox
    face_w = x2 - x1
    cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
    cw = min(face_w * bust, img_w)
    ch = cw / aspect
    if ch > img_h:
        ch = img_h
        cw = ch * aspect
    left = float(np.clip(cx - cw / 2, 0, img_w - cw))
    top = float(np.clip(cy - ch * face_top, 0, img_h - ch))
    return int(round(left)), int(round(top)), int(round(cw)), int(round(ch))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--front", required=True, help="frontal photo (defines the crop)")
    ap.add_argument("--extra", nargs="*", default=[], help="other angles of the same person, same framing")
    ap.add_argument("--out", default="assets/prepared/default")
    ap.add_argument("--width", type=int, default=1080)
    ap.add_argument("--height", type=int, default=1920)
    ap.add_argument("--bust", type=float, default=2.8, help="crop width in face widths (bigger = more body)")
    ap.add_argument("--face-top", type=float, default=0.30, help="face centre position from the top of the crop (0-1)")
    ap.add_argument("--cpu", action="store_true")
    args = ap.parse_args()

    wrapper, cropper, _, crop_cfg = build_models(force_cpu=args.cpu)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    paths = [Path(args.front)] + [Path(p) for p in args.extra]
    imgs = []
    for p in paths:
        bgr = cv2.imread(str(p), cv2.IMREAD_COLOR)
        if bgr is None:
            raise SystemExit(f"Cannot read {p}")
        imgs.append(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))

    ref_h, ref_w = imgs[0].shape[:2]
    left, top, cw, ch = bust_rect(
        detect_face_bbox(cropper, imgs[0]), ref_w, ref_h, args.bust, args.face_top, args.width / args.height
    )
    print(f"crop rect on {ref_w}x{ref_h}: x={left} y={top} w={cw} h={ch} -> {args.width}x{args.height}")

    sources = []
    for i, (p, img) in enumerate(zip(paths, imgs)):
        if img.shape[:2] != (ref_h, ref_w):
            print(f"  note: {p.name} is {img.shape[1]}x{img.shape[0]}, resizing to {ref_w}x{ref_h} before cropping")
            img = cv2.resize(img, (ref_w, ref_h), interpolation=cv2.INTER_AREA)
        crop = img[top : top + ch, left : left + cw]
        interp = cv2.INTER_LANCZOS4 if cw < args.width else cv2.INTER_AREA
        out = cv2.resize(crop, (args.width, args.height), interpolation=interp)

        info = cropper.crop_source_image(out, crop_cfg)
        if info is None:
            print(f"  SKIP {p.name}: no face found after cropping")
            continue
        kp = wrapper.get_kp_info(wrapper.prepare_source(info["img_crop_256x256"]))
        pose = {k: round(float(kp[k].item()), 1) for k in ("yaw", "pitch", "roll")}

        name = "front.png" if i == 0 else f"angle_{i:02d}_{p.stem}.png"
        cv2.imwrite(str(out_dir / name), cv2.cvtColor(out, cv2.COLOR_RGB2BGR))
        sources.append({"file": name, "origin": p.name, **pose})
        print(f"  {name:32s} yaw={pose['yaw']:+6.1f}  pitch={pose['pitch']:+6.1f}  roll={pose['roll']:+6.1f}")

    yaws = sorted(s["yaw"] for s in sources)
    gaps = np.diff(yaws) if len(yaws) > 1 else []
    if len(sources) > 1 and max(gaps) > 45:
        print(f"  WARNING: large gap between source angles ({max(gaps):.0f} deg); switching there may look jumpy.")
    if len(sources) > 1 and min(gaps) < 8:
        print("  WARNING: two sources have almost the same yaw; one of them is probably redundant.")

    manifest = {"size": [args.width, args.height], "crop": [left, top, cw, ch], "sources": sources}
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False))
    print(f"wrote {out_dir / 'manifest.json'} ({len(sources)} source(s))")


if __name__ == "__main__":
    main()
