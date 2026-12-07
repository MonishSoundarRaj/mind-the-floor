"""When does a content-free baseline score well? (reviewer item 5)

For each dataset, the evenly spaced baseline (N tuned on train or 2-fold) is
scored against three versions of the annotations:
  real       the official annotations
  gaps       each rater's own gaps between boundaries, in shuffled order
             (spacing kept, alignment to the video lost)
  uniform    the same number of boundaries per rater at uniform random positions
If "gaps" matches "real", spacing alone (count, regularity, tolerance) predicts
the baseline's score, and the video content plays no part in it.
Also reports the quantities that drive it: tolerance relative to the median gap,
and raters per clip.
"""

import json, os, re
import numpy as np
from audit_baselines import load_gt, even_n
from rescore import per_video_counts, f1_from

ROOT = os.path.dirname(os.path.abspath(__file__))


def tapos(subset):
    ann = json.load(open(os.path.join(ROOT, "data/tapos/tapos_annotation.json")))
    out = {}
    for vid, v in ann.items():
        for sid, s in v.items():
            st = s["substages"]
            if s["subset"] != subset or len(st) <= 2:
                continue
            L = st[-1] - st[0] + 1
            out[f"{vid}_{sid}"] = {"f1_consis_avg": 1.0, "video_duration": float(L),
                                   "substages_timestamps": [[float(b - st[0]) for b in st[1:-1]]]}
    return out


def perturb(gt, mode, seed=0):
    rng = np.random.default_rng(seed)
    out = {}
    for v, g in gt.items():
        d = float(g["video_duration"])
        new = []
        for r in g["substages_timestamps"]:
            r = sorted(float(x) for x in r)
            if mode == "uniform":
                lo = min(0.03 * d, d / 2)
                new.append(sorted(rng.uniform(lo, d - lo, len(r)).tolist()))
            else:  # shuffle this rater's own gaps, keep first-boundary offset distribution
                gaps = np.diff([0.0] + r + [d])
                rng.shuffle(gaps)
                new.append(list(np.cumsum(gaps)[:-1]))
        g2 = dict(g)
        g2["substages_timestamps"] = new
        out[v] = g2
    return out


def stats(gt, rel):
    gaps, raters = [], []
    for g in gt.values():
        if float(g["f1_consis_avg"]) < 0.3:
            continue
        d = float(g["video_duration"])
        raters.append(len(g["substages_timestamps"]))
        for r in g["substages_timestamps"]:
            gaps += list(np.diff([0.0] + sorted(float(x) for x in r) + [d]) / d)
    return rel / np.median(gaps), np.mean(raters)


def tune_n(gt, ns=range(1, 13)):
    return max(ns, key=lambda n: f1_from(per_video_counts(gt, even_n(gt, n), 0.05)))


if __name__ == "__main__":
    sets = {
        "Kinetics-GEBD val": (load_gt("k400_mr345_val_min_change_duration0.3.pkl"),
                              load_gt("k400_mr345_train_min_change_duration0.3.pkl")),
        "TAPOS val": (tapos("val"), tapos("train")),
        "HMDB-GEBD": (load_gt("hmdb_mr345_min_change_duration0.3.pkl"), None),
    }
    print(f"{'dataset':18s} {'N':>3s} {'tol/median gap':>15s} {'raters':>7s} {'real':>7s} {'gaps':>7s} {'uniform':>8s}")
    for name, (ev, tune_on) in sets.items():
        n = tune_n(tune_on if tune_on is not None else ev)
        ratio, nr = stats(ev, 0.05)
        p = even_n(ev, n)
        f_real = f1_from(per_video_counts(ev, p, 0.05))
        f_gaps = np.mean([f1_from(per_video_counts(perturb(ev, "gaps", s), p, 0.05)) for s in range(3)])
        f_unif = np.mean([f1_from(per_video_counts(perturb(ev, "uniform", s), p, 0.05)) for s in range(3)])
        print(f"{name:18s} {n:3d} {ratio:15.2f} {nr:7.1f} {f_real:7.3f} {f_gaps:7.3f} {f_unif:8.3f}", flush=True)
