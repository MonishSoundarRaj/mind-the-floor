"""Reviewer must-haves that need no training:
1. No-video baselines tuned for Avg F1 (tuned on train, scored on val).
2. Why random placement scores 0.546 here and PA-Random 0.336 in the GEBD
   paper: F1 of N uniformly random boundaries as a function of N.
3. Do annotated positions matter to the grid? Replace every rater's boundaries
   with the same number of uniformly random positions and re-score the grid.
4. A normalized protocol: per tolerance, (F1 - grid) / (human - grid), with
   one rater held out per clip as the human and every method scored against
   the remaining raters; averaged over tolerances.
"""

import os, pickle
import numpy as np
from audit_baselines import load_gt, grid, even_n, random_n
from rescore import per_video_counts, f1_from, ddm_predictions, loo

ROOT = os.path.dirname(os.path.abspath(__file__))
REL = np.round(np.arange(0.05, 0.51, 0.05), 2)
tr = load_gt("k400_mr345_train_min_change_duration0.3.pkl")
va = load_gt("k400_mr345_val_min_change_duration0.3.pkl")


def f1(gt, p, t=0.05, agg="max"):
    return f1_from(per_video_counts(gt, p, t, agg))


def avgf1(gt, p):
    return float(np.mean([f1(gt, p, t) for t in REL]))


print("== 1. No-video baselines tuned for Avg F1 (train -> val) ==")
n_best = max(range(1, 13), key=lambda n: avgf1(tr, even_n(tr, n)))
k_best = max([1.0, 1.5, 2.0, 2.5, 3.0, 4.0], key=lambda k: avgf1(tr, grid(tr, k)))
for name, p in [(f"{n_best} evenly spaced", even_n(va, n_best)), (f"grid every {k_best}s", grid(va, k_best))]:
    print(f"  {name:22s} val Avg F1 {avgf1(va, p):.3f}  (F1@0.05 {f1(va, p):.3f})")

print("\n== 2. Random placement: F1@0.05 vs. number of boundaries per clip (val) ==")
print("  " + "  ".join(f"N={n}:{f1(va, random_n(va, n)):.3f}" for n in [1, 2, 3, 4, 5, 6, 8, 10]))

print("\n== 3. Grid vs. annotations with positions scrambled (counts kept) ==")
rng = np.random.default_rng(0)
scr = {}
for v, g in va.items():
    d = float(g["video_duration"])
    lo, hi = min(0.3, d / 2), max(d - 0.3, min(0.3, d / 2))
    g2 = dict(g)
    g2["substages_timestamps"] = [sorted(rng.uniform(lo, hi, len(r)).tolist()) for r in g["substages_timestamps"]]
    scr[v] = g2
for name, p in [("grid every 1 s", grid(va, 1.0)), ("9 evenly spaced", even_n(va, 9))]:
    print(f"  {name:16s} real annotations F1@0.05 {f1(va, p):.3f}   scrambled positions {f1(scr, p):.3f}")

print("\n== 4. Normalized score per tolerance: (F1 - grid) / (human - grid), held-out rater as human ==")
held, human = loo(va)
head = np.load(os.path.join(ROOT, "results", "head_single_s0_val_scores.npy"))
vids = pickle.load(open(os.path.join(ROOT, "data/published/tp/packed_val_vids.pkl"), "rb"))
head_pred = {}
for i, v in enumerate(vids):
    s = head[i]
    head_pred[v] = [3 * k / float(va[v]["fps"]) for k in range(len(s))
                    if s[k] >= 0.1 and s[k] == s[max(0, k - 3):k + 4].max()]
tp = pickle.load(open(os.path.join(ROOT, "data/published/tp/code/multif-pred_outputs/submission.pkl"), "rb"))
methods = {"DDM-Net": ddm_predictions(va), "Temporal Perceiver": tp, "our head (1M)": head_pred,
           "9 evenly spaced": even_n(held, 9), "human": human}
tols = [0.01, 0.02, 0.03, 0.05, 0.10]
g = {t: f1(held, grid(held, 1.0), t) for t in tols}
rows = {}
for m, p in methods.items():
    rows[m] = [(f1(held, p, t) - g[t]) / (f1(held, human, t) - g[t]) for t in tols]
print("  tolerance:          " + "  ".join(f"{t:>6.2f}" for t in tols) + "    mean")
for m, r in rows.items():
    print(f"  {m:20s}" + "  ".join(f"{x:+6.2f}" for x in r) + f"   {np.mean(r):+.2f}")
