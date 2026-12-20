# -*- coding: utf-8 -*-
"""rev2_prepare.py — SIVP R1 修订实验数据准备（CPU，约 10-20 分钟）。

读取 DUO 原始 YOLO 数据（images/train, images/test, labels/train, labels/test），生成：
  - images/train_uep, images/test_uep      （UEP：WB+sat，与论文 B1 相同；若已存在则跳过）
  - images/train_gwfix, images/test_gwfix  （经典固定强度 gray-world：gains = mean_gray/mean_ch，无自适应/无 0.9 上限）
  - images/train_mixed, labels/train_mixed （混合训练集：按文件名哈希一半原图、一半 UEP 图；标签软链接）
  - images/test_mixedval, labels/test_mixedval（混合模型的训练期验证集：raw test + UEP test 各一份）
  - DUO.yaml / DUO_uep.yaml / DUO_gwfix.yaml / DUO_mixed.yaml
用法：
  python rev2_prepare.py --data /root/autodl-tmp/DUO [--workers 16]
"""
import argparse
import concurrent.futures as cf
import hashlib
import os
import shutil
import sys
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "scripts"))
from uep import (estimate_cast, adaptive_white_balance, estimate_saturation,
                 adaptive_saturate)  # noqa: E402


def uep_enhance(img):
    """论文的 UEP（B1）：自适应白平衡 + 自适应饱和度（WB+sat），不含 CLAHE。
    与 scripts/deferred_experiments.py::uep 及 scripts/m4_wb_sat_multiseed.py::wb_sat_enhance 一致。"""
    cast = estimate_cast(img)
    sat = estimate_saturation(img)          # 统计量取自原始输入
    out = adaptive_white_balance(img, cast)
    return adaptive_saturate(out, sat)


def gw_fixed(img: np.ndarray) -> np.ndarray:
    """经典 gray-world 白平衡（固定强度、无自适应、无 0.9 衰减）：
    通道增益 = mean_gray / mean_ch（均值下限 1e-6 防零除），裁剪到 [0,255] 后转 uint8。"""
    m = img.mean(axis=(0, 1))
    gray = float(m.mean())
    gains = gray / np.maximum(m, 1e-6)
    out = img.astype(np.float32) * gains.reshape(1, 1, 3)
    return np.clip(out, 0, 255).astype(np.uint8)


def _apply_worker(args):
    kind, src, dst = args
    img = cv2.imread(src)
    if img is None:
        return src
    if kind == "uep":
        out = uep_enhance(img)
    elif kind == "gwfix":
        out = gw_fixed(img)
    else:
        raise ValueError(kind)
    cv2.imwrite(dst, out)
    return None


def _count(d: Path, suffix=".jpg"):
    return sum(1 for p in d.glob("*" + suffix) if p.is_file() or p.is_symlink())


def make_images(kind: str, src_dir: Path, dst_dir: Path, workers: int):
    srcs = sorted([p for p in src_dir.glob("*.jpg") if p.is_file()])
    if _count(dst_dir) >= len(srcs) and len(srcs) > 0:
        print(f"[skip] {dst_dir} 已有 {_count(dst_dir)}/{len(srcs)} 张")
        return
    dst_dir.mkdir(parents=True, exist_ok=True)
    tasks = [(kind, str(s), str(dst_dir / s.name)) for s in srcs
             if not (dst_dir / s.name).exists()]
    print(f"[gen ] {kind}: {len(tasks)} 张 -> {dst_dir}")
    n = workers or max(1, (os.cpu_count() or 4) - 1)
    failed = []
    with cf.ProcessPoolExecutor(max_workers=n) as ex:
        for i, err in enumerate(ex.map(_apply_worker, tasks, chunksize=16)):
            if err:
                failed.append(err)
            if (i + 1) % 1000 == 0:
                print(f"   {kind} {i+1}/{len(tasks)}")
    print(f"[ok  ] {kind}: {len(tasks)} 张完成, 失败 {len(failed)}")
    if failed:
        print("失败示例:", failed[:5])


def link_or_copy(src: Path, dst: Path):
    if dst.exists() or dst.is_symlink():
        return
    try:
        os.symlink(str(src.resolve()), str(dst))
    except OSError:
        shutil.copy2(src, dst)


def make_mixed(data: Path):
    """train_mixed：按文件名 md5 的奇偶，一半取 raw 图、一半取 UEP 图（文件名不变，标签共用）。"""
    raw = data / "images/train"
    uep = data / "images/train_uep"
    lab = data / "labels/train"
    out_img = data / "images/train_mixed"
    out_lab = data / "labels/train_mixed"
    out_img.mkdir(parents=True, exist_ok=True)
    out_lab.mkdir(parents=True, exist_ok=True)
    names = sorted(p.name for p in raw.glob("*.jpg"))
    if not names:
        raise SystemExit(f"no jpg in {raw}")
    n_raw = n_uep = 0
    for name in names:
        h = hashlib.md5(name.encode("utf-8")).digest()[0]
        src = (raw if h % 2 == 0 else uep) / name
        if h % 2 == 0:
            n_raw += 1
        else:
            n_uep += 1
        link_or_copy(src, out_img / name)
        lp = lab / (Path(name).stem + ".txt")
        if lp.exists():
            link_or_copy(lp, out_lab / (Path(name).stem + ".txt"))
    print(f"[mixed] train_mixed: raw={n_raw} uep={n_uep} total={len(names)}")


def make_mixedval(data: Path):
    """test_mixedval：raw test 与 UEP test 都放入（文件名加 raw_/uep_ 前缀），供混合模型训练期 val 用。"""
    out_img = data / "images/test_mixedval"
    out_lab = data / "labels/test_mixedval"
    out_img.mkdir(parents=True, exist_ok=True)
    out_lab.mkdir(parents=True, exist_ok=True)
    for prefix, img_dir in (("raw_", data / "images/test"), ("uep_", data / "images/test_uep")):
        for p in sorted(img_dir.glob("*.jpg")):
            link_or_copy(p, out_img / (prefix + p.name))
            lp = data / "labels/test" / (p.stem + ".txt")
            if lp.exists():
                link_or_copy(lp, out_lab / (prefix + p.stem + ".txt"))
    print(f"[mixed] test_mixedval: {_count(out_img)} 张")


def ensure_label_alias(data: Path, split_new: str, split_src: str):
    """labels/<split_new>/ = labels/<split_src>/ 的逐文件软链接（ultralytics 要求图像目录同级有同名 labels 目录）。"""
    src = data / "labels" / split_src
    dst = data / "labels" / split_new
    dst.mkdir(parents=True, exist_ok=True)
    n = 0
    for p in src.glob("*.txt"):
        link_or_copy(p, dst / p.name)
        n += 1
    print(f"[labels] labels/{split_new} <- labels/{split_src} ({n})")


def write_yaml(path: Path, data: Path, train: str, val: str, test: str):
    body = (f"path: {data.as_posix()}\ntrain: {train}\nval: {val}\ntest: {test}\n"
            "names:\n  0: holothurian\n  1: echinus\n  2: scallop\n  3: starfish\n")
    path.write_text(body, encoding="utf-8")
    print("[yaml]", path.name)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="/root/autodl-tmp/DUO")
    ap.add_argument("--workers", type=int, default=0)
    args = ap.parse_args()
    data = Path(args.data)
    required = [data / "images/train", data / "images/test", data / "labels/train", data / "labels/test"]
    for r in required:
        if not r.exists():
            raise SystemExit(f"缺少 {r} —— 请先解压 DUO_data.zip 到 {data.parent} 得到 {data}")
    print("数据根:", data, "| train:", _count(data / "images/train"),
          "| test:", _count(data / "images/test"))

    # UEP（论文 B1 的增强）
    make_images("uep", data / "images/train", data / "images/train_uep", args.workers)
    make_images("uep", data / "images/test", data / "images/test_uep", args.workers)
    # 固定强度 gray-world
    make_images("gwfix", data / "images/train", data / "images/train_gwfix", args.workers)
    make_images("gwfix", data / "images/test", data / "images/test_gwfix", args.workers)
    # 新 split 的 labels 目录（ultralytics: labels/<split> 必须存在）
    ensure_label_alias(data, "train_uep", "train")
    ensure_label_alias(data, "test_uep", "test")
    ensure_label_alias(data, "train_gwfix", "train")
    ensure_label_alias(data, "test_gwfix", "test")
    # 混合训练集 与 混合验证集
    make_mixed(data)
    make_mixedval(data)

    write_yaml(data / "DUO.yaml", data, "images/train", "images/test", "images/test")
    write_yaml(data / "DUO_uep.yaml", data, "images/train_uep", "images/test_uep", "images/test_uep")
    write_yaml(data / "DUO_gwfix.yaml", data, "images/train_gwfix", "images/test_gwfix", "images/test_gwfix")
    write_yaml(data / "DUO_mixed.yaml", data, "images/train_mixed", "images/test_mixedval", "images/test_mixedval")
    print("prepare 完成。")


if __name__ == "__main__":
    main()
