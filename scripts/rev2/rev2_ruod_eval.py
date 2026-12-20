# -*- coding: utf-8 -*-
"""rev2_ruod_eval.py — RUOD cross-dataset re-evaluation with the exact WB+sat UEP operator.

Assumes:
  /root/sivp/ruod/raw/{images/test,labels/test,RAW.yaml}
  /root/sivp/ruod/wbsat/{images/test,labels/test,WBSAT.yaml}
  /root/sivp/weights/{B0_v2,B0_s1,B0_s2,B1ws,B1ws_s1,B1ws_s2}.pt
Usage:
  python rev2_ruod_eval.py --weights B1ws_s1,B1ws_s2 --data raw --out extra_results/ruod_raw_b1ws.json
  python rev2_ruod_eval.py --weights B0_v2,B0_s1,B0_s2,B1ws,B1ws_s1,B1ws_s2 --data wbsat --out extra_results/ruod_wbsat.json
"""
import argparse
import json
from pathlib import Path

NAMES = {0: "holothurian", 1: "echinus", 2: "scallop", 3: "starfish"}


def evaluate(weights: Path, yaml_path: Path):
    from ultralytics import YOLO
    r = YOLO(str(weights)).val(data=str(yaml_path), imgsz=640, verbose=False, device=0)
    per = {int(i): float(a) for i, a in zip(r.box.ap_class_index, r.box.ap50)}
    return dict(mAP50=round(float(r.box.map50), 4), mAP50_95=round(float(r.box.map), 4),
                per_class_AP50={NAMES[c]: round(per.get(c, 0.0), 4) for c in NAMES})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", required=True)
    ap.add_argument("--data", choices=["raw", "wbsat"], required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    root = Path("/root/sivp/ruod")
    yaml_path = root / args.data / ("RAW.yaml" if args.data == "raw" else "WBSAT.yaml")
    out = {}
    for w in args.weights.split(","):
        w = w.strip()
        res = evaluate(Path("/root/sivp/weights") / f"{w}.pt", yaml_path)
        out[w] = res
        print(w, args.data, res["mAP50"], res["mAP50_95"], flush=True)
    op = Path(args.out)
    if not op.is_absolute():
        op = Path("/root/sivp/SIVP_rev2") / op
    op.parent.mkdir(parents=True, exist_ok=True)
    op.write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding="utf-8")
    print("saved", op)


if __name__ == "__main__":
    main()
