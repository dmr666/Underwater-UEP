# -*- coding: utf-8 -*-
"""stats_paired.py — recompute the paired statistics reported in the SIVP revision.

Reads:
  results_per_seed/results_dump/{B0,B1ws,B2ws,wb,sat,clahe}_seed{0,1,2}.json
  results_rev2/rev2_{gwfix,rawlca,mixed}_seed{0,1,2}.json
  results_rev2/extra_results/{missing_cells.json,ruod_cross.json}   (if present)
Writes:
  results_rev2/stats_summary.json

All comparisons are two-sided paired t-tests over seed-matched runs (df=2, n=3),
using the sample standard deviation of the per-seed differences and a 95% CI
with t_{0.975,2} = 4.302652729911275. Underpowered by design; CIs are reported.
"""
import glob
import json
import os
import statistics as st
from pathlib import Path

from scipy import stats

ROOT = Path(__file__).resolve().parent.parent
DUMP = ROOT / "results_per_seed" / "results_dump"
RR = ROOT / "results_rev2"
OUT = RR / "stats_summary.json"
CLASSES = ["holothurian", "echinus", "scallop", "starfish"]
TCRIT = stats.t.ppf(0.975, 2)


def _load(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _pv(a, b):
    d = [y - x for x, y in zip(a, b)]
    mean = st.mean(d)
    sd = st.stdev(d)
    t = mean / (sd / 3 ** 0.5)
    p = 2 * stats.t.sf(abs(t), 2)
    ci = TCRIT * sd / 3 ** 0.5
    return dict(mean_diff=round(mean, 4), ci95=[round(mean - ci, 4), round(mean + ci, 4)],
                t=round(t, 2), p=round(float(p), 4))


def _ms(v):
    return [round(st.mean(v), 4), round(st.stdev(v), 4)]


def main():
    D = {os.path.basename(f)[:-5]: _load(f) for f in glob.glob(str(DUMP / "*.json"))}
    R = {os.path.basename(f)[:-5]: _load(f) for f in glob.glob(str(RR / "*.json"))}

    def vec(pre, key="mAP50"):
        return [D[f"{pre}_seed{i}"][key] for i in range(3)]

    def per(pre, cls):
        return [D[f"{pre}_seed{i}"]["per_class_AP50"][cls] for i in range(3)]

    out = {}
    for a, b in [("B0", "B1ws"), ("B1ws", "B2ws"), ("B0", "B2ws"), ("B0", "wb"),
                 ("B0", "sat"), ("B0", "clahe"), ("B1ws", "wb")]:
        k = f"{a}_vs_{b}"
        out[k] = {"mAP50": _pv(vec(a), vec(b)), "mAP50_95": _pv(vec(a, "mAP50_95"), vec(b, "mAP50_95"))}
        for c in CLASSES:
            out[k][f"ap50_{c}"] = _pv(per(a, c), per(b, c))

    # pairs where the difference is b - a (keep consistent with the dump naming above)
    out["gwfix_vs_B0"] = {
        "mAP50": _pv(vec("B0"), [R[f"rev2_gwfix_seed{i}"]["test"]["gwfix_best"]["mAP50"] for i in range(3)]),
        "mAP50_95": _pv(vec("B0", "mAP50_95"), [R[f"rev2_gwfix_seed{i}"]["test"]["gwfix_best"]["mAP50_95"] for i in range(3)]),
    }
    out["rawlca_vs_B0"] = {
        "mAP50": _pv(vec("B0"), [R[f"rev2_rawlca_seed{i}"]["test"]["raw_best"]["mAP50"] for i in range(3)]),
        "mAP50_95": _pv(vec("B0", "mAP50_95"), [R[f"rev2_rawlca_seed{i}"]["test"]["raw_best"]["mAP50_95"] for i in range(3)]),
    }
    if all(f"rev2_mixed_seed{i}" in R for i in range(3)):
        out["mixed_raw_vs_B0"] = {"mAP50": _pv(vec("B0"), [R[f"rev2_mixed_seed{i}"]["test"]["raw_best"]["mAP50"] for i in range(3)])}
        out["mixed_uep_vs_B1"] = {"mAP50": _pv(vec("B1ws"), [R[f"rev2_mixed_seed{i}"]["test"]["uep_best"]["mAP50"] for i in range(3)])}
        out["mixed_raw_best"] = {k: _ms([R[f"rev2_mixed_seed{i}"]["test"]["raw_best"][k] for i in range(3)]) for k in ["mAP50", "mAP50_95"]}
        out["mixed_uep_best"] = {k: _ms([R[f"rev2_mixed_seed{i}"]["test"]["uep_best"][k] for i in range(3)]) for k in ["mAP50", "mAP50_95"]}

    for pre in ["B0", "B1ws", "B2ws", "wb", "sat", "clahe"]:
        out[f"summary_{pre}"] = {
            "mAP50": _ms(vec(pre)), "mAP50_95": _ms(vec(pre, "mAP50_95")),
            **{c: _ms(per(pre, c)) for c in CLASSES},
        }
    for exp, subs in [("gwfix", ["gwfix_best", "gwfix_last"]), ("rawlca", ["raw_best", "raw_last"]),
                      ("mixed", ["raw_best", "raw_last", "uep_best", "uep_last"])]:
        if not all(f"rev2_{exp}_seed{i}" in R for i in range(3)):
            continue
        for s in subs:
            out[f"summary_rev2_{exp}_{s}"] = {
                "mAP50": _ms([R[f"rev2_{exp}_seed{i}"]["test"][s]["mAP50"] for i in range(3)]),
                "mAP50_95": _ms([R[f"rev2_{exp}_seed{i}"]["test"][s]["mAP50_95"] for i in range(3)]),
            }

    mc = RR / "extra_results" / "missing_cells.json"
    if mc.exists():
        m = _load(mc)
        out["missing_B0_on_test50"] = {
            "mAP50": _ms([m[f"B0_{t}_on_test50"]["mAP50"] for t in ["v2", "s1", "s2"]]),
            "mAP50_95": _ms([m[f"B0_{t}_on_test50"]["mAP50_95"] for t in ["v2", "s1", "s2"]]),
        }
        out["missing_G50_on_raw"] = {
            "mAP50": _ms([m[f"G50_s{t}_on_raw"]["mAP50"] for t in ["0", "1", "2"]]),
            "mAP50_95": _ms([m[f"G50_s{t}_on_raw"]["mAP50_95"] for t in ["0", "1", "2"]]),
        }
    OUT.write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding="utf-8")
    print("wrote", OUT)


if __name__ == "__main__":
    main()
