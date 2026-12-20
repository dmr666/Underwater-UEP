# -*- coding: utf-8 -*-
"""rev2_train.py — SIVP 审稿人1 的三组新实验（每次训练 150 epochs，与论文协议一致）。

三组实验：
  gwfix  : 固定强度 gray-world 白平衡基线（无自适应、无 0.9 衰减）—— 回应 R1.2
  rawlca : raw 输入 + YOLOv8n + LCA（309 参数）           —— 回应 R1.7
  mixed  : 混合 raw/UEP 训练集（50% 原图 + 50% UEP 图）     —— 回应 R1.4

用法（在服务器上，工作目录 = 本脚本所在目录）：
  python rev2_prepare.py --data /root/autodl-tmp/DUO --workers 16   # 先准备数据（CPU）
  python rev2_train.py --exp gwfix --seed 0                         # 单次
  python rev2_train.py --exp all                                    # 三组 × 3 seeds 顺序跑
  bash run_rev2.sh 0                                              # 同上（带日志）
每次训练完成后，对 best.pt 与 last.pt 都在对应测试集上评测并存 JSON：
  results_rev2/<run_name>.json
"""
import argparse
import csv
import json
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "scripts"))

CFG = dict(epochs=150, batch=8, imgsz=640, optimizer="AdamW", lr0=0.00125, patience=0,
           deterministic=True, pretrained=False, exist_ok=True, plots=True, val=True)

EXPS = {
    "gwfix": dict(model="yolov8n.yaml", attn=False, data="DUO_gwfix.yaml",
                  tests=[("gwfix", "DUO_gwfix.yaml")],
                  desc="fixed gray-world (classic, full strength) 3-seed baseline"),
    "rawlca": dict(model="configs/yolov8n_attn.yaml", attn=True, data="DUO.yaml",
                   tests=[("raw", "DUO.yaml")],
                   desc="raw input + YOLOv8n + LCA (309 params) 3-seed"),
    "mixed": dict(model="yolov8n.yaml", attn=False, data="DUO_mixed.yaml",
                  tests=[("raw", "DUO.yaml"), ("uep", "DUO_uep.yaml")],
                  desc="mixed raw/UEP training (50/50 by file hash), 3-seed"),
}
NAMES = {0: "holothurian", 1: "echinus", 2: "scallop", 3: "starfish"}


def log(*a):
    print(time.strftime("[%H:%M:%S]"), *a, flush=True)


def register_lca_if_needed(exp):
    if not EXPS[exp]["attn"]:
        return
    sys.path.insert(0, str(HERE / "ultralytics_patch"))
    from attention import register_attention
    register_attention()


def evaluate(weights: Path, yaml_path: Path, device):
    from ultralytics import YOLO
    r = YOLO(str(weights)).val(data=str(yaml_path), imgsz=640, verbose=False, device=device)
    per = {int(i): float(a) for i, a in zip(r.box.ap_class_index, r.box.ap50)}
    return dict(mAP50=round(float(r.box.map50), 4), mAP50_95=round(float(r.box.map), 4),
                per_class_AP50={NAMES[c]: round(per.get(c, 0.0), 4) for c in NAMES})


def read_results_csv(run_dir: Path):
    f = run_dir / "results.csv"
    if not f.exists():
        return None
    rows = list(csv.DictReader(open(f)))
    if not rows:
        return None
    k = [c for c in rows[0] if "mAP50(B)" in c][0]
    vals = [float(x[k]) for x in rows]
    return dict(epochs=len(vals), best_mAP50=max(vals), last_mAP50=vals[-1])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp", choices=list(EXPS) + ["all"], required=True)
    ap.add_argument("--seed", type=int, default=None, help="不传则跑 0,1,2")
    ap.add_argument("--data", default="/root/autodl-tmp/DUO")
    ap.add_argument("--project", default=str(HERE / "runs_rev2"))
    ap.add_argument("--results", default=str(HERE / "results_rev2"))
    ap.add_argument("--device", default="0")
    ap.add_argument("--epochs", type=int, default=None)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--smoke", action="store_true", help="1 epoch 冒烟（名字加 smoke_，不写结果 JSON）")
    args = ap.parse_args()

    data = Path(args.data)
    project = Path(args.project)
    resdir = Path(args.results)
    resdir.mkdir(parents=True, exist_ok=True)
    seeds = [args.seed] if args.seed is not None else [0, 1, 2]
    exps = list(EXPS) if args.exp == "all" else [args.exp]

    for exp in exps:
        spec = EXPS[exp]
        for seed in seeds:
            run_name = f"{'smoke_' if args.smoke else ''}rev2_{exp}_seed{seed}"
            run_project = project.parent / "runs_smoke" if args.smoke else project
            run_dir = run_project / run_name
            best = run_dir / "weights" / "best.pt"
            last = run_dir / "weights" / "last.pt"
            # ---- train ----
            if not best.exists():
                register_lca_if_needed(exp)
                from ultralytics import YOLO
                model_yaml = str(HERE / spec["model"]) if "/" in spec["model"] else spec["model"]
                log(f"[train] {run_name} data={spec['data']} model={spec['model']} device={args.device}")
                cfg = dict(CFG)
                if args.epochs is not None:
                    cfg["epochs"] = args.epochs
                if args.smoke:
                    cfg["epochs"] = 1
                    cfg["plots"] = False
                model = YOLO(model_yaml)
                model.train(data=str(data / spec["data"]), name=run_name, project=str(run_project),
                            seed=seed, device=args.device, workers=args.workers, **cfg)
                log(f"[train done] {run_name}")
            else:
                log(f"[skip train] {run_name} 已有 best.pt")

            if args.smoke:
                continue
            # ---- eval best & last on each test set ----
            rec = dict(exp=exp, seed=seed, run=run_name, desc=spec["desc"], data=str(data),
                       test={}, train_curve=read_results_csv(run_dir))
            for split, yname in spec["tests"]:
                ypath = data / yname
                if not ypath.exists():
                    log(f"!! 缺 {ypath}，先跑 rev2_prepare.py")
                    continue
                if best.exists():
                    rec["test"][f"{split}_best"] = evaluate(best, ypath, args.device)
                    log(f"[eval] {run_name} {split} best  mAP50={rec['test'][f'{split}_best']['mAP50']}")
                if last.exists():
                    rec["test"][f"{split}_last"] = evaluate(last, ypath, args.device)
                    log(f"[eval] {run_name} {split} last  mAP50={rec['test'][f'{split}_last']['mAP50']}")
            out = resdir / f"{run_name}.json"
            out.write_text(json.dumps(rec, indent=1, ensure_ascii=False), encoding="utf-8")
            log(f"[saved] {out}")
    log("ALL DONE")


if __name__ == "__main__":
    main()
