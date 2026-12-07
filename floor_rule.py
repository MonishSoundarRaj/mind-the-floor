"""Predict each benchmark's blind floor from a few annotation statistics, then
compare with the measured floor.

Grounding (mIoU). Statistics: mean and variance of the moment's relative centre
and relative length (4 numbers). Prediction: simulate windows from two Beta
distributions with those moments, then take the best single fixed window on the
simulated set. Measured: the best single fixed window on the real eval set, in
hindsight (the whole video is one of the candidates).
Boundaries (F1@0.05, official best-rater scoring). Statistics: mean boundaries
per rater, coefficient of variation of the gaps, raters per clip (3 numbers).
Prediction: simulate raters whose boundaries come from a renewal process with
Gamma gaps, then score N evenly spaced boundaries (best N). Measured: the best
evenly spaced baseline on the real eval set.
"""

import json, os
import numpy as np
from audit_baselines import load_gt, even_n
from rescore import per_video_counts, f1_from
from blind_vtg import charades, anet, qvh
from blind_vtg2 import nextgqa, rextime, etbench
from blind_vtg3 import timelens, tvgbench
from generality import tapos

ROOT = os.path.dirname(os.path.abspath(__file__))
rng = np.random.default_rng(0)
GRID = [(a, b) for a in np.arange(0, 0.96, 0.02) for b in np.arange(a + 0.04, 1.0001, 0.02)]


def rel_windows(data):
    out = []
    for x in data:
        d = x[1]
        s, e = max(0.0, x[2][0][0]) / d, min(d, x[2][0][1]) / d
        if e > s:
            out.append((s, e))
    return np.array(out)


def best_fixed_miou(R):
    best = 0.0
    for a, b in GRID:
        inter = np.clip(np.minimum(b, R[:, 1]) - np.maximum(a, R[:, 0]), 0, None)
        union = np.maximum(b, R[:, 1]) - np.minimum(a, R[:, 0])
        best = max(best, float(np.mean(inter / union)))
    return 100 * best


def beta(mean, var, n):
    mean = np.clip(mean, 1e-3, 1 - 1e-3)
    var = min(var, mean * (1 - mean) * 0.999)
    k = mean * (1 - mean) / var - 1
    return rng.beta(mean * k, (1 - mean) * k, n)


def predict_grounding(R, n=20000):
    c, L = (R[:, 0] + R[:, 1]) / 2, R[:, 1] - R[:, 0]
    cs, ls = beta(c.mean(), c.var(), n), beta(L.mean(), L.var(), n)
    s, e = np.clip(cs - ls / 2, 0, 1), np.clip(cs + ls / 2, 0, 1)
    keep = e > s
    return best_fixed_miou(np.stack([s[keep], e[keep]], 1))


def boundary_stats(gt):
    counts, cvs, raters = [], [], []
    for g in gt.values():
        if float(g["f1_consis_avg"]) < 0.3:
            continue
        d = float(g["video_duration"])
        raters.append(len(g["substages_timestamps"]))
        for r in g["substages_timestamps"]:
            counts.append(len(r))
            if len(r) >= 1:
                gaps = np.diff([0.0] + sorted(float(x) for x in r) + [d])
                cvs.append(gaps.std() / gaps.mean())
    return np.mean(counts), np.mean(cvs), int(round(np.mean(raters)))


def predict_boundaries(mean_count, cv, raters, n_clips=3000):
    shape = 1.0 / max(cv, 1e-3) ** 2
    gt = {}
    for i in range(n_clips):
        rs = []
        for _ in range(raters):
            k = rng.poisson(mean_count)
            gaps = rng.gamma(shape, 1.0, k + 1)
            rs.append(list(np.cumsum(gaps / gaps.sum())[:-1] * 10.0))
        gt[i] = {"f1_consis_avg": 1.0, "video_duration": 10.0, "substages_timestamps": rs}
    return 100 * max(f1_from(per_video_counts(gt, even_n(gt, n), 0.05)) for n in range(1, 13))


def measured_boundaries(gt):
    return 100 * max(f1_from(per_video_counts(gt, even_n(gt, n), 0.05)) for n in range(1, 13))


if __name__ == "__main__":
    rows = []
    grounding = {
        "Charades-STA": charades()[1]["test"], "ActivityNet Captions": anet()[1]["val_2"],
        "QVHighlights": [x[:3] for x in qvh()[1]["val"]], "NExT-GQA": nextgqa("test"),
        "ReXTime": rextime("val"), "Charades-TimeLens": timelens("charades"),
        "ActivityNet-TimeLens": timelens("activitynet"), "QVHighlights-TimeLens": timelens("qvhighlights"),
        "TVGBench": [x[:3] for x in tvgbench()], "E.T. EPM (Ego4D-NLQ)": etbench("epm", "ego4d_nlq"),
    }
    print("grounding (mIoU of the best single fixed window)")
    for name, data in grounding.items():
        R = rel_windows(data)
        p, m = predict_grounding(R), best_fixed_miou(R)
        rows.append(("grounding", name, p, m))
        print(f"  {name:24s} predicted {p:5.1f}   measured {m:5.1f}   (mean moment share {100 * (R[:, 1] - R[:, 0]).mean():.1f}%)", flush=True)
    print("boundaries (F1@0.05 of the best evenly spaced baseline)")
    for name, gt in [("Kinetics-GEBD", load_gt("k400_mr345_val_min_change_duration0.3.pkl")),
                     ("HMDB-GEBD", load_gt("hmdb_mr345_min_change_duration0.3.pkl")), ("TAPOS", tapos("val"))]:
        mc, cv, r = boundary_stats(gt)
        p, m = predict_boundaries(mc, cv, r), measured_boundaries(gt)
        rows.append(("boundaries", name, p, m))
        print(f"  {name:24s} predicted {p:5.1f}   measured {m:5.1f}   (boundaries/rater {mc:.2f}, gap CV {cv:.2f}, raters {r})", flush=True)
    json.dump(rows, open(os.path.join(ROOT, "results", "floor_rule.json"), "w"), indent=1)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(9, 4.2))
    for ax, kind, label in [(axes[0], "grounding", "mIoU"), (axes[1], "boundaries", "F1@0.05")]:
        pts = [r for r in rows if r[0] == kind]
        lo = min(min(r[2], r[3]) for r in pts) - 5
        hi = max(max(r[2], r[3]) for r in pts) + 5
        ax.plot([lo, hi], [lo, hi], color="#999999", lw=1, ls="--")
        for _, n, p, m in pts:
            ax.scatter(p, m, s=28, color="#2f6db5", zorder=3)
            ax.annotate(n, (p, m), fontsize=7, xytext=(4, 3), textcoords="offset points")
        ax.set_xlim(lo, hi)
        ax.set_ylim(lo, hi)
        ax.set_xlabel(f"predicted from annotation statistics ({label})")
        ax.set_ylabel(f"measured blind floor ({label})")
        ax.set_title("moment grounding" if kind == "grounding" else "event boundaries", fontsize=10)
    fig.tight_layout()
    out = os.path.join(ROOT, "results", "floor_rule.png")
    fig.savefig(out, dpi=200)
    print("figure:", out)
