# Response to Reviewers

**Manuscript:** What Does Zero-Parameter Underwater Enhancement Buy a Real-Time Detector? A Controlled Multi-Seed Study of Train–Test Consistency

**Journal:** Signal, Image and Video Processing

**Submission ID:** 922deaaf-4ad5-4667-89c5-53da0c2f1001

**Author:** Lihua Dai

**Date:** 21 December 2026

Dear Editor and Reviewer,

We thank the reviewer for the careful and constructive report. The revision follows the editor's format request: the manuscript is now 10 pages in the Springer-SIVP double-column LaTeX `[iicol]` format, with the LaTeX source (including the official `sn-jnl.cls`, bibliography style and all figures) and the compiled PDF submitted. This response is provided as a separate file; the revised manuscript contains no tracked changes.

The revision adds three new three-seed experiments (fixed-strength gray-world baseline; raw-input + LCA; mixed raw/enhanced training; 9 training runs under the identical protocol), fills the two missing cells of Table 2, re-evaluates the cross-dataset RUOD test set with the exact WB+sat operator, replaces all main statistical tests with paired tests over seed-matched runs (reporting 95% confidence intervals), reports end-to-end latency on a single hardware configuration including the white-balance-only variant, and clarifies Algorithm 1, data ordering, checkpoint selection and the repository. Unless stated otherwise, all p-values are two-sided paired t-tests over seed-matched runs (df = 2, n = 3); they are underpowered, so we now report confidence intervals and do not draw equivalence claims from non-significant results. The repository is updated at `https://github.com/dmr666/Underwater-UEP` (tag `v1.2-revision`), and a Supplementary Material document (SM) contains the full statistical tables, timing protocol, RUOD details and the complete limitations statement.

## Point-by-point response

### Reviewer 1, Comment 1 — Novelty

> The scientific novelty is limited. The adverse effects of enhancement-induced distribution shift have already been investigated in underwater object detection. The authors should distinguish their contribution from recent enhancement–detection studies and clarify what new insight is established beyond conventional distribution-shift observations.

**Response.** We agree and have rewritten Section 1 and the contribution list. We no longer present the existence of distribution shift as a new observation. The related-work/novelty paragraph now explicitly distinguishes our work from joint enhancement–detection networks (Ref. [6]) and hybrid handcrafted–learned pipelines (Ref. [11]), and we added four recent references (Refs. [12]–[15]: Wang et al. 2024; UnitModule 2024; Shape-Guided Detection 2024; RCAR 2024) with a one-sentence contrast each: they optimise the enhancement itself, whereas our zero-parameter operator is deliberately simple so accuracy changes can be attributed to the training/test protocol rather than to a new network.

The contribution is now stated as (i) a controlled, seed-matched quantification of the cost of each train/test mismatch (including the two previously missing cells and mixed-domain training), (ii) an explicit null result for adaptivity on DUO: the gate saturates for 92% of training images, UEP matches raw within noise, and a classic fixed-strength gray-world baseline is statistically indistinguishable, and (iii) a 309-parameter attention control run on both raw and enhanced inputs. The Abstract, Introduction and Conclusion were moderated accordingly (`statistically unchanged`, `non-significant`, `no equivalence is claimed`).

### Reviewer 1, Comment 2 — Fixed-strength gray-world baseline

> Table 1 does not establish an advantage for the complete UEP operator. White balance alone achieves 81.5% mAP50, compared with 80.6% for full UEP. Furthermore, the adaptive white-balance strength reaches its upper bound for 92% of training images. A conventional fixed-strength gray-world baseline is needed to establish the benefit of the proposed adaptive formulation.

**Response.** We ran the requested conventional baseline: classic fixed-strength gray-world white balance (gains = mean_gray/mean_ch, no adaptive clamp, no saturation), three seeds, identical schedule. It reaches **0.8069 ± 0.0100 mAP50** (0.5973 ± 0.0095 mAP50-95), statistically indistinguishable from raw (0.8058 ± 0.0045; paired +0.11 points, 95% CI −3.02 to +3.24, p = 0.90) and from UEP (0.8064 ± 0.0022; paired p = 0.95).

We therefore **withdraw any claim that the adaptive formulation provides a benefit**. Our own measurement confirms this: 92.0% of training images reach the upper bound (only 8.0% retain any adaptivity, mean α = 0.983; `duo_stats.json`), which is the same saturation effect the reviewer highlights. The text now states that, because the gate saturates for 92.0% of DUO training images, UEP behaves as a bounded fixed-strength gray-world stage on DUO. We also report honestly that WB-only (0.8146 ± 0.0056) is numerically the strongest single-stage variant, is not distinguishable from UEP overall (+0.82 points, p = 0.18), and is slightly higher than UEP on holothurian (+0.94 points, p = 0.002); we no longer claim that the saturation term is beneficial. New Table 1 row 2; Section 4.3; Abstract, Introduction, Section 4.4 and Conclusion revised.

### Reviewer 1, Comment 3 — Statistical inference

> The reported holothurian improvement of 1.7 AP50 points is not statistically significant (p = 0.15). Similarly, failure to detect a significant difference in overall mAP does not establish performance equivalence. Please report paired confidence intervals, consistently justify the choice of paired or independent statistical tests, and moderate the abstract and conclusion accordingly.

**Response.** We now use paired t-tests over seed-matched runs (df = 2) consistently for all main comparisons, report 95% confidence intervals, and explicitly state that non-significance is not equivalence. Key revised numbers:

- Overall B1 − B0 mAP50: **+0.06 points, 95% CI −1.03 to +1.15, t = 0.24, p = 0.84**; mAP50-95: −0.55 points, CI −1.85 to +0.75, p = 0.21.
- Holothurian B1 − B0: **+1.67 AP50 points, 95% CI −1.48 to +4.82, t = 2.29, p = 0.15** (not significant; no equivalence claim).
- B2 − B1 mAP50: +0.5 points, 95% CI −0.02 to +1.02, t = 4.17, **p = 0.053** (this replaces the earlier independent-samples p = 0.024). Nominal per-class p-values for holothurian (0.024) and scallop (0.034) do **not** survive Holm–Bonferroni correction (p_adj = 0.096 and 0.104).

The Abstract, Introduction, Section 4.3 and Conclusion have been rewritten to remove overstated statistical language. Because DUO has no separate validation split, we also report epoch-150 (last-epoch) robustness: the three-seed means for B0/B1/B1-wb change only from 0.806/0.806/0.815 to 0.804/0.805/0.814 and the paired conclusions are unchanged. Full statistics are in SM Sec. S1.

### Reviewer 1, Comment 4 — Missing cells, mixed training, and "necessity"

> Table 2 provides useful evidence of train–test mismatch. However, two configurations in the raw/half-strength/full-strength matrix are missing. More importantly, mixed raw–enhanced training should be evaluated before concluding that identical preprocessing is necessary. The current experiments establish sensitivity to the tested mismatches rather than a general necessity of identical preprocessing.

**Response.** Both actions were taken.

1. The two missing cells were run (three seeds each). Raw-trained B0 on the half-strength test set: **0.778 ± 0.007 mAP50 / 0.567 ± 0.008 mAP50-95** (−2.8 points vs. its raw-test result). Half-strength-trained model on raw test: **0.787 ± 0.006 / 0.583 ± 0.006** (−2.7 points vs. its own consistent setting). Table 2 now has all nine cells.
2. Mixed raw/enhanced training was evaluated: a model trained on a balanced 50% raw + 50% WB+sat mixture (filename-hash split of the 6,671 training images; same 150-epoch schedule; three seeds) reaches **0.806 ± 0.002** mAP50 on raw test (B0 0.806 ± 0.005; paired −0.03 points, 95% CI −1.65 to +1.59, p = 0.95) and **0.798 ± 0.003** on WB+sat test (B1 0.806 ± 0.002; paired −0.88 points, 95% CI −1.66 to −0.10, p = 0.040). Mixed training therefore keeps raw-domain accuracy and comes within about 0.9 mAP50 points of consistent UEP training on the enhanced test, while avoiding the large mismatch penalties; consistent training remains slightly best. The mixed checkpoint was selected on the union of raw and WB+sat test sets (2,222 images), whereas B1 was selected on the WB+sat test set only, so part of the 0.9-point gap may reflect this selection difference.

Accordingly, the manuscript no longer claims that identical preprocessing is necessary: it states that large losses arise when the test-time processing is absent from training (29.6 and 16.5 points), that balanced mixed training avoids most of this loss (raw accuracy preserved; −0.9 points on the enhanced test, p = 0.040), and that consistent training remains slightly best. The Abstract, Section 4.3, Conclusion and Limitations were aligned; we tested one balanced mixture and make no general claim about all mixed schemes. Section 4.3 and Limitations; full details in SM Sec. S2.

### Reviewer 1, Comment 5 — Balanced interpretation of Section 4.7 and RUOD details

> Section 4.7 requires more balanced interpretation. In DUO-to-RUOD transfer, consistent enhancement achieves 0.530 mAP50, substantially below the raw-to-raw result of 0.678. The authors should explicitly discuss this negative transfer result and clarify the four-class mapping, image selection procedure, and evaluation population used for RUOD.

**Response.** We thank the reviewer for raising this, because checking it exposed an implementation inconsistency that we have now corrected. The earlier RUOD enhanced test set had been generated with the legacy three-stage UEPv1 prototype (WB + CLAHE + saturation), not with the two-stage WB+sat operator used throughout the paper. We regenerated the RUOD test set with the canonical WB+sat operator (`scripts/uep_wb_sat.py`) and re-evaluated all three seeds of the DUO-trained B0 (raw) and B1ws (WB+sat) models on it. The corrected three-seed results are: B0 raw-trained on RUOD raw 0.678±0.001, on RUOD WB+sat 0.430±0.018 (−24.8 points); B1ws WB+sat-trained on RUOD raw 0.541±0.050, on RUOD WB+sat 0.696±0.006. Thus, with the correct operator, consistent WB+sat transfer (0.696) is comparable to and slightly above raw-to-raw (0.678), not "negative transfer" as the earlier 0.530 figure suggested; the earlier 0.530 number is superseded. The consistency requirement itself holds across datasets (each model prefers the test domain matching its training domain; inference-only enhancement costs 24.8 points), and we claim no cross-domain advantage. Section 4.7, the Abstract, the Limitations paragraph and SM Sec. S5 have been rewritten accordingly.

The RUOD protocol is now specified: 9,800 training and 4,200 test images over ten classes; the four classes shared with DUO are retained (holothurian, echinus, scallop, starfish; original category IDs 1–4 mapped to 0–3); all images are kept, with images containing none of the four classes kept as background examples with empty label files; kept boxes 23,894 (train) and 10,553 (test). The single-seed status of the pretrained and RUOD from-scratch regimes is now stated. Manifests are released (`manifests/ruod_train_manifest.csv`, `ruod_test_manifest.csv`). The RUOD from-scratch runs (0.817 raw / 0.821 consistent UEP) were generated with the same two-stage WB+sat operator (`deferred_experiments.py::uep` via `suppl_m4_m6.py::m6b`), not the legacy prototype, so they are unaffected by the correction.

### Reviewer 1, Comment 6 — Computational advantage and unified end-to-end latency

> The computational advantage is not sufficiently established. Although UEP introduces no trainable parameters, its CPU preprocessing accounts for approximately 87% of the estimated combined processing time. The reported 22 FPS is calculated from component timings rather than directly measured end-to-end throughput. Please report complete pipeline latency under a unified hardware configuration and include the white-balance-only variant.

**Response.** We measured the complete pipeline end to end on one unified hardware configuration (Intel Xeon Gold 6430 with one OpenCV/PyTorch thread, NVIDIA RTX 4090, FP32, batch size 1), on 100 native-resolution DUO test images, applying enhancement before letterbox/resize to 640 × 640 exactly as in training and evaluation (median per image):

| Pipeline (native-resolution input) | Preprocessing | Detection | End-to-end | Throughput |
|---|---|---|---|---|
| Raw input | 0 ms | 6.6 ms | 6.6 ms | 150.9 FPS |
| White-balance-only | 145.0 ms | 7.5 ms | 152.5 ms | 6.6 FPS |
| Full UEP (WB+sat) | 171.3 ms | 7.5 ms | 178.8 ms | 5.6 FPS |

CPU preprocessing is about **96%** of the measured end-to-end latency. The earlier 22 FPS figure was a component-level projection at 640 × 640 (40 ms operator + 6 ms detector), not an end-to-end measurement at native resolution; we have replaced it in the Abstract, Section 4.5 and Conclusion with the measured 5.6 FPS (white-balance-only 6.6 FPS) and state that multi-threading/C++/GPU preprocessing and embedded-hardware latency remain future work. Timing script, raw measurements and protocol are released (`scripts/rev2/rev2_extra.py`, mode `timing`; results in `results_rev2/extra_results/timing_e2e.json`; SM Sec. S3).

### Reviewer 1, Comment 7 — Attention control on raw inputs

> The attention comparison is described as parameter-matched, although UEP introduces zero trainable parameters and LCA introduces 309. A raw-input YOLOv8n with LCA would help distinguish the effect of attention from its interaction with enhancement.

**Response.** We removed the phrase "parameter-matched" and ran the requested raw-input + LCA control (three seeds, identical schedule): it reaches **0.8097 ± 0.0055 mAP50** (0.6081 ± 0.0065 mAP50-95), i.e. **+0.39 points vs. raw B0** (paired 95% CI −1.71 to +2.49, t = 0.80, **p = 0.51**), compared with +0.5 points for UEP+LCA (p = 0.053). LCA is therefore a marginal, statistically non-significant addition on **both** raw and enhanced inputs; we do not interpret it as a gain conditional on enhancement. New Table 1 row 8 and Section 4.3; contribution 3 revised.

### Reviewer 1, Comment 8 — Algorithm 1, ordering, checkpoint selection

> Algorithm 1 should specify numerical safeguards for zero or near-zero channel means, clipping, rounding, and HSV conversion. The authors should also clarify whether enhancement is performed before or after resizing and data augmentation, and document validation-based checkpoint selection separately from final test evaluation.

**Response.** Algorithm 1 now specifies: channel means floored at 10⁻⁶; gain multiplication in float32, clipping to [0, 255], and truncation to uint8; OpenCV 8-bit BGR→HSV convention (H in  [0,180), S,V in  [0,255]); saturation measured on the original input image; saturation scaling in float32, clip and truncate. Section 3.2 states explicitly that enhancement is applied to the full-resolution image **before** the detector's letterbox/resize to 640 × 640 and **before** any training augmentation, identically for training and test images; the implementation is `scripts/uep_wb_sat.py` (canonical WB+sat operator). For checkpoint selection, Section 4.2 now states that DUO provides train/test splits only, so the labelled test split was used to select best checkpoints and also for reporting (coupling selection and evaluation); as a selection-free check we report epoch-150 metrics (means 0.804/0.805/0.814 for B0/B1/B1-wb vs. 0.806/0.806/0.815 for best checkpoints, conclusions unchanged). This limitation is repeated in the Limitations paragraph.

### Reviewer 1, Comment 9 — Reproducibility repository

> The declared reproducibility repository should contain the complete seed-level results, preprocessing implementation, dataset manifests, training configurations, statistical scripts, and timing measurements.

**Response.** The repository at `https://github.com/dmr666/Underwater-UEP` is updated to tag `v1.2-revision` and now contains:

- complete seed-level results (best and last checkpoints, per-class AP50) for all main and new experiments: `results_per_seed/results_dump/`, `results_rev2/`;
- the canonical preprocessing implementation of UEP (WB + adaptive saturation, with numerical safeguards): `scripts/uep_wb_sat.py` (identical to `scripts/deferred_experiments.py::uep`); `scripts/uep.py` is marked as the earlier UEPv1 prototype and is not the operator of the main tables;
- dataset manifests: `manifests/duo_train_manifest.csv`, `duo_test_manifest.csv`, `ruod_train_manifest.csv`, `ruod_test_manifest.csv`;
- training configurations and logs for every run: `runs/*/args.yaml`, `runs/*/results.csv`, `runs_rev2/` (new runs), `results_rev2/`;
- statistical scripts and summaries: `scripts/stats_paired.py`, `results_rev2/stats_summary.json`;
- timing measurements and script: `scripts/rev2/rev2_extra.py` (`python scripts/rev2/rev2_extra.py timing`), `results_rev2/extra_results/timing_e2e.json`;
- trained checkpoints and the Supplementary Material PDF (`docs/` / tag).

The Data availability statement was updated accordingly.

### Editorial request — Format and files

The revised manuscript is 10 pages in Springer-SIVP double-column LaTeX `[iicol]` format (official `sn-jnl.cls`), and we will upload (i) the LaTeX source archive including `sn-jnl.cls`, `sn-mathphys.bst`, and all figures, (ii) the compiled PDF, (iii) this separate "Response to reviewers" file, and (iv) the Supplementary Material PDF.

We hope the revision addresses the reviewer's concerns and thank the reviewer again for the helpful report.