"""Blind-proof ("hard") subsets and bootstrap CIs for the blind floors.

For each grounding benchmark, three blind predictors that never see the video
(whole video; best fixed relative window tuned on the train/tuning split; text
kNN over query words + video length). A query is blind-solvable if any of them
reaches IoU >= 0.3 with a ground-truth window; the hard subset is everything else.
Bootstrap 95% CIs (1,000 resamples of queries) are reported for each blind
predictor's mIoU and R@0.5 on the full set.

Writes results/hard_subsets/<benchmark>.json with the hard query keys
(video, query) so models can be scored on full vs. hard subsets later.
"""

import json, os
import numpy as np
from blind_vtg import charades, anet, qvh, text_knn, best_window
from blind_vtg2 import nextgqa, rextime
from blind_vtg3 import timelens

ROOT = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(ROOT, "results", "hard_subsets")
os.makedirs(OUT, exist_ok=True)
rng = np.random.default_rng(0)


def iou(p, g):
    inter = max(0.0, min(p[1], g[1]) - max(p[0], g[0]))
    union = max(p[1], g[1]) - min(p[0], g[0])
    return inter / union if union > 0 else 0.0


def blind_ious(train, test):
    a, b = best_window(train)
    preds = {"whole video": [(0.0, x[1]) for x in test],
             "fixed window": [(a * x[1], b * x[1]) for x in test],
             "text kNN": text_knn(train, test)}
    return {m: np.array([max(iou(pr, g) for g in x[2]) for pr, x in zip(p, test)]) for m, p in preds.items()}


def ci(v, f, n=1000):
    idx = rng.integers(0, len(v), size=(n, len(v)))
    s = np.array([f(v[i]) for i in idx])
    return np.percentile(s, 2.5), np.percentile(s, 97.5)


ch_train, ch = charades()
an_train, an = anet()
qv_train, qv = qvh()
ng_val, ng_test = nextgqa("val"), nextgqa("test")
sets = {
    "charades-sta": (ch_train, ch["test"]),
    "activitynet-val2": (an_train, an["val_2"]),
    "nextgqa-test": (ng_val, ng_test),
    "rextime-val": (rextime("train"), rextime("val")),
    "charades-timelens": (ch_train, timelens("charades")),
    "activitynet-timelens": (an_train, timelens("activitynet")),
    "qvhighlights-timelens": ([x[:3] for x in qv_train], timelens("qvhighlights")),
}
summary = {}
print(f"{'benchmark':24s} {'n':>6s}  {'blind predictor':13s} {'mIoU [95% CI]':>22s} {'R@0.5 [95% CI]':>22s}")
for name, (train, test) in sets.items():
    test = [x[:3] for x in test]
    I = blind_ious([x[:3] for x in train], test)
    for m, v in I.items():
        lo, hi = ci(v, np.mean)
        lo5, hi5 = ci(v, lambda z: np.mean(z >= 0.5))
        print(f"{name:24s} {len(v):6d}  {m:13s} {100*v.mean():6.1f} [{100*lo:5.1f},{100*hi:5.1f}]   {100*np.mean(v>=0.5):6.1f} [{100*lo5:5.1f},{100*hi5:5.1f}]")
    best = np.max(np.stack(list(I.values())), 0)
    hard = [i for i in range(len(test)) if best[i] < 0.3]
    summary[name] = {"queries": len(test), "blind_solvable_at_0.3": round(100 * np.mean(best >= 0.3), 1),
                     "blind_solvable_at_0.5": round(100 * np.mean(best >= 0.5), 1), "hard_subset_size": len(hard)}
    json.dump([{"query": test[i][0], "duration": test[i][1], "windows": test[i][2]} for i in hard],
              open(os.path.join(OUT, f"{name}.json"), "w"))
print()
for k, v in summary.items():
    print(f"{k:24s} {v}")
json.dump(summary, open(os.path.join(OUT, "summary.json"), "w"), indent=1)
