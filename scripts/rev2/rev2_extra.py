# -*- coding: utf-8 -*-
"""rev2_extra.py — 补齐 Table 2 两个空格 + 统一硬件端到端计时（在 BitaHub 4090 服务器上跑）。

用法：
  /opt/conda/bin/python rev2_extra.py missing   # 生成 test50 图并评 B0/G50 两个缺格
  /opt/conda/bin/python rev2_extra.py timing    # 统一硬件端到端计时（raw / WB-only / UEP）
"""
import argparse
import concurrent.futures as cf
import json
import os
import statistics as st
import sys
import time
from pathlib import Path

import cv2
import numpy as np

DATA = Path("/root/sivp/DUO")
WTS = Path("/root/sivp/weights")
OUT = Path("/root/sivp/SIVP_rev2/extra_results")
OUT.mkdir(parents=True, exist_ok=True)

# ---- UEP 算子（与论文 scripts/uep.py 及 results_deferred 相同参数） ----
def estimate_cast(img):
    m = np.mean(img, axis=(0, 1)); g = float(np.mean(m))
    return float(np.max(np.abs(g / np.maximum(m, 1e-6) - 1.0)))

def adaptive_white_balance(img, cast, wb_max=0.9, alpha_clip=0.25):
    m = np.mean(img, axis=(0, 1)); g = float(np.mean(m))
    ratios = g / np.maximum(m, 1e-6)
    alpha = min(cast / alpha_clip, 1.0)
    gains = 1.0 + (ratios - 1.0) * wb_max * alpha
    return np.clip(img.astype(np.float32) * gains.reshape(1, 1, 3), 0, 255).astype(np.uint8)

def estimate_saturation(img):
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    return float(np.mean(hsv[..., 1]) / 255.0)

def adaptive_saturate(img, sat, sat_min=1.0, sat_max=1.35):
    factor = sat_min + (1.0 - sat) * (sat_max - sat_min)
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV).astype(np.float32)
    hsv[..., 1] = np.clip(hsv[..., 1] * factor, 0, 255)
    return cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2BGR)

def uep(img, wb_max=0.9, alpha_clip=0.25, sat_max=1.35):
    # 与 scripts/deferred_experiments.py::uep 及 m4_wb_sat_multiseed.py 完全一致：
    # 饱和度统计取自原始输入 img（不是白平衡后的图）。
    cast = estimate_cast(img); sat = estimate_saturation(img)
    out = adaptive_white_balance(img, cast, wb_max, alpha_clip)
    return adaptive_saturate(out, sat, 1.0, sat_max)

HALF = dict(wb_max=0.45, alpha_clip=0.25, sat_max=1.175)

def _half_worker(args):
    src, dst = args
    img = cv2.imread(src)
    if img is None:
        return src
    cv2.imwrite(dst, uep(img, **HALF))
    return None

def make_test50():
    src = DATA / "images/test"; dst = DATA / "images/test50"
    dst.mkdir(parents=True, exist_ok=True)
    if len(list(dst.glob("*.jpg"))) < 1111:
        files = sorted(src.glob("*.jpg"))
        tasks = [(str(f), str(dst / f.name)) for f in files if not (dst / f.name).exists()]
        print("gen test50:", len(tasks), flush=True)
        with cf.ProcessPoolExecutor(max_workers=12) as ex:
            list(ex.map(_half_worker, tasks, chunksize=16))
    lab_dst = DATA / "labels/test50"; lab_dst.mkdir(exist_ok=True)
    if len(list(lab_dst.glob("*.txt"))) < 1100:
        for p in sorted((DATA / "labels/test").glob("*.txt")):
            q = lab_dst / p.name
            if not q.exists():
                os.symlink(str(p.resolve()), str(q))
    y = DATA / "DUO_test50.yaml"
    y.write_text(f"path: {DATA.as_posix()}\ntrain: images/test50\nval: images/test50\ntest: images/test50\n"
                 "names:\n  0: holothurian\n  1: echinus\n  2: scallop\n  3: starfish\n", encoding="utf-8")
    print("test50 ready", len(list(dst.glob('*.jpg'))), flush=True)

NAMES = {0: "holothurian", 1: "echinus", 2: "scallop", 3: "starfish"}

def evaluate(weights, yaml_path, device="0"):
    from ultralytics import YOLO
    r = YOLO(str(weights)).val(data=str(yaml_path), imgsz=640, verbose=False, device=device)
    per = {int(i): float(a) for i, a in zip(r.box.ap_class_index, r.box.ap50)}
    return dict(mAP50=round(float(r.box.map50), 4), mAP50_95=round(float(r.box.map), 4),
                per_class_AP50={NAMES[c]: round(per.get(c, 0.0), 4) for c in NAMES})

def cmd_missing():
    make_test50()
    y50 = DATA / "DUO_test50.yaml"; yraw = DATA / "DUO.yaml"
    rec = {}
    for tag in ["B0_v2", "B0_s1", "B0_s2"]:
        rec[f"{tag}_on_test50"] = evaluate(WTS / f"{tag}.pt", y50)
        print(tag, "on test50", rec[f"{tag}_on_test50"]["mAP50"], flush=True)
    for tag in ["G50_s0", "G50_s1", "G50_s2"]:
        rec[f"{tag}_on_raw"] = evaluate(WTS / f"{tag}.pt", yraw)
        print(tag, "on raw", rec[f"{tag}_on_raw"]["mAP50"], flush=True)
    (OUT / "missing_cells.json").write_text(json.dumps(rec, indent=1, ensure_ascii=False), encoding="utf-8")
    print("saved", OUT / "missing_cells.json")

def cmd_timing(n_images=100):
    import torch
    from ultralytics import YOLO
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    files = sorted((DATA / "images/test").glob("*.jpg"))[:n_images]
    variants = {
        "raw": (lambda im: im, WTS / "B0_v2.pt"),
        "wb_only": (lambda im: adaptive_white_balance(im, estimate_cast(im)), WTS / "B1_wb.pt"),
        "uep": (lambda im: uep(im), WTS / "B1_v2.pt"),
    }
    res = {"host": os.uname().nodename, "n_images": len(files), "cv_threads": 1, "torch_threads": 1,
           "gpu": torch.cuda.get_device_name(0), "half": False, "dtype": "fp32",  # predict() is called without half=True
           "results": {}}
    for name, (pre_fn, w) in variants.items():
        model = YOLO(str(w))
        # warmup
        for f in files[:10]:
            im = cv2.imread(str(f)); out = pre_fn(im)
            model.predict(out, imgsz=640, device="0", verbose=False)
        pre_t, pred_t, tot_t = [], [], []
        for f in files:
            im = cv2.imread(str(f))
            t0 = time.perf_counter(); pim = pre_fn(im); t1 = time.perf_counter()
            model.predict(pim, imgsz=640, device="0", verbose=False)
            t2 = time.perf_counter()
            pre_t.append((t1 - t0) * 1000); pred_t.append((t2 - t1) * 1000); tot_t.append((t2 - t0) * 1000)
        res["results"][name] = {
            "pre_ms_median": round(st.median(pre_t), 2), "pred_ms_median": round(st.median(pred_t), 2),
            "total_ms_median": round(st.median(tot_t), 2), "total_ms_mean": round(st.mean(tot_t), 2),
            "fps_median": round(1000.0 / st.median(tot_t), 2),
        }
        print(name, res["results"][name], flush=True)
    # CPU model name
    try:
        for line in open("/proc/cpuinfo"):
            if line.startswith("model name"):
                res["cpu"] = line.split(":", 1)[1].strip(); break
    except Exception:
        pass
    (OUT / "timing_e2e.json").write_text(json.dumps(res, indent=1, ensure_ascii=False), encoding="utf-8")
    print("saved", OUT / "timing_e2e.json")

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["missing", "timing"])
    args = ap.parse_args()
    if args.mode == "missing":
        cmd_missing()
    else:
        cmd_timing()
