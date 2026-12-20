# -*- coding: utf-8 -*-
"""Canonical UEP operator used in the paper (WB + adaptive saturation, zero parameters).

This is the exact operator used to build the enhanced training/test sets for the
paper's main tables (B1, B2, mixed, half-strength, graded matrix):
  1) estimate color cast c = max_r |mean_gray / mean_r - 1| on the original BGR uint8 image
  2) adaptive white balance: gains = 1 + (mean_gray/mean_r - 1) * wb_max * min(c/alpha_clip, 1)
  3) saturation statistic s = mean(HSV S)/255, measured on the ORIGINAL input image
  4) adaptive saturation on the white-balanced image: S *= 1 + (1 - s) * (sat_max - 1)

Numerical safeguards (match the paper's Algorithm 1):
  - channel means floored at 1e-6
  - gain multiplication in float32, clipped to [0, 255], truncated to uint8
  - OpenCV 8-bit BGR<->HSV (H in [0,180), S,V in [0,255])
  - saturation scaling in float32, clipped to [0, 255], truncated to uint8

Default constants: wb_max=0.9, alpha_clip=0.25, sat_max=1.35.
Half strength (used for G_train50 / WB+sat_50_): wb_max=0.45, alpha_clip=0.25, sat_max=1.175.

NOTE: scripts/uep.py contains the earlier UEPv1 prototype whose `enhance()` also runs
adaptive CLAHE; that prototype is NOT the operator of the paper's main tables. Use this
file (or scripts/deferred_experiments.py::uep, identical) for reproducibility.
"""
import argparse
from pathlib import Path

import cv2
import numpy as np

DEFAULTS = dict(wb_max=0.9, alpha_clip=0.25, sat_max=1.35)
HALF = dict(wb_max=0.45, alpha_clip=0.25, sat_max=1.175)


def estimate_cast(img: np.ndarray) -> float:
    m = np.mean(img, axis=(0, 1))          # BGR channel means
    gray = float(np.mean(m))
    ratios = gray / np.maximum(m, 1e-6)
    return float(np.max(np.abs(ratios - 1.0)))


def estimate_saturation(img: np.ndarray) -> float:
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    return float(np.mean(hsv[..., 1]) / 255.0)


def uep_wb_sat(img: np.ndarray, wb_max: float = 0.9, alpha_clip: float = 0.25,
               sat_max: float = 1.35) -> np.ndarray:
    """Apply the paper's UEP (WB + adaptive saturation) to a BGR uint8 image."""
    m = np.mean(img, axis=(0, 1))
    gray = float(np.mean(m))
    ratios = gray / np.maximum(m, 1e-6)
    cast = float(np.max(np.abs(ratios - 1.0)))
    alpha = min(cast / alpha_clip, 1.0)
    sat = estimate_saturation(img)          # original input image
    gains = 1.0 + (ratios - 1.0) * wb_max * alpha
    out = img.astype(np.float32) * gains.reshape(1, 1, 3)
    out = np.clip(out, 0, 255).astype(np.uint8)
    factor = 1.0 + (1.0 - sat) * (sat_max - 1.0)
    hsv = cv2.cvtColor(out, cv2.COLOR_BGR2HSV).astype(np.float32)
    hsv[..., 1] = np.clip(hsv[..., 1] * factor, 0, 255)
    return cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2BGR)


def _worker(args):
    src, dst, kw = args
    im = cv2.imread(str(src))
    if im is None:
        return str(src)
    out = uep_wb_sat(im, **kw)
    ok, buf = cv2.imencode(".jpg", out, [cv2.IMWRITE_JPEG_QUALITY, 95])
    if ok:
        Path(dst).write_bytes(buf.tobytes())
    return None


def main():
    ap = argparse.ArgumentParser(description="Canonical UEP (WB + adaptive saturation) batch tool")
    ap.add_argument("input_dir")
    ap.add_argument("output_dir")
    ap.add_argument("--half", action="store_true", help="use half-strength constants")
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()
    kw = HALF if args.half else DEFAULTS
    src = Path(args.input_dir); dst = Path(args.output_dir); dst.mkdir(parents=True, exist_ok=True)
    tasks = [(p, dst / p.name, kw) for p in sorted(src.glob("*.jpg")) if not (dst / p.name).exists()]
    import concurrent.futures as cf
    with cf.ProcessPoolExecutor(max_workers=args.workers) as ex:
        for i, err in enumerate(ex.map(_worker, tasks, chunksize=16)):
            if err:
                print("FAILED", err)
    print(f"done {len(tasks)} images -> {dst}")


if __name__ == "__main__":
    main()
