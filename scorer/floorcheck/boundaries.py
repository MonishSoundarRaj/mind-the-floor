"""floorcheck.boundaries: Generic Event Boundary Detection scoring with content-free floors.

Reports the official GEBD metrics (F1 at Rel.Dis thresholds, best rater per video) next to a normalized score that
places every method between the best no-video baseline (0) and human agreement (1).
Ground truth: the official mr345 pickle (as produced by the GEBD release notebook).
Predictions: {video_id: [boundary times in seconds]}.
Command line: floorcheck boundaries --gt <mr345.pkl> [--pred <submission.pkl>] [--bootstrap N] [--json OUT]
(Until 2026-12-05 this was the separate top-level package gebd_eval; same functions, same results.)
"""

import pickle
import numpy as np

REL_DIS = [round(0.05 * i, 2) for i in range(1, 11)]   # official Avg F1 thresholds
STRICT = [0.01, 0.02, 0.03]                            # recommended normalized-score tolerances

# No-video floors chosen on the Kinetics-GEBD train split (one held-out rater
# per clip), per tolerance: ("even", N) = N evenly spaced boundaries per clip,
# ("grid", k) = one boundary every k seconds.
DEFAULT_FLOORS = {0.01: ("even", 12), 0.02: ("even", 12), 0.03: ("even", 12),
                  0.05: ("even", 9), 0.10: ("grid", 1.5)}


def load_gt(path):
    with open(path, "rb") as f:
        return pickle.load(f, encoding="latin1")


def video_counts(gt, pred, rel=0.05, agg="max"):
    """Per eligible video (tp, detections, positives), following the official
    Challenge_eval_Code/eval.py. agg="max" keeps the best rater (official);
    agg="mean" averages the counts over raters."""
    rows = []
    for vid, g in gt.items():
        if float(g["f1_consis_avg"]) < 0.3:
            continue
        raters = g["substages_timestamps"]
        dur = float(g["video_duration"])
        det = [d for d in pred.get(vid, []) if 0 <= d <= dur]
        if not det:
            rows.append((0.0, 0.0, float(len(raters[0]))))
            continue
        tps, poss, f1s = [], [], []
        for gts in raters:
            off = np.abs(np.subtract.outer(np.asarray(gts, float), np.asarray(det, float)))
            tp = 0
            for i in range(len(gts)):
                if off.shape[1] == 0:
                    break
                j = int(np.argmin(off[i]))
                if off[i, j] <= rel * dur:
                    tp += 1
                    off = np.delete(off, j, 1)
            npos = len(gts)
            rec = 1.0 if npos == 0 else tp / npos
            prec = tp / len(det)
            f1s.append(0.0 if rec + prec == 0 else 2 * rec * prec / (rec + prec))
            tps.append(tp)
            poss.append(npos)
        if agg == "max":
            b = int(np.argmax(f1s))
            rows.append((tps[b], len(det), poss[b]))
        else:
            rows.append((float(np.mean(tps)), len(det), float(np.mean(poss))))
    return np.array(rows, float)


def f1(counts):
    tp, nd, npos = counts.sum(0)
    p = tp / nd if nd else 0.0
    r = tp / npos if npos else 1.0
    return 0.0 if p + r == 0 else 2 * p * r / (p + r)


def official_f1(gt, pred, rel=0.05, agg="max"):
    return f1(video_counts(gt, pred, rel, agg))


def avg_f1(gt, pred):
    return float(np.mean([official_f1(gt, pred, r) for r in REL_DIS]))


def held_out_human(gt, seed=0):
    """One rater per clip becomes the 'human' prediction; GT keeps the others."""
    rng = np.random.default_rng(seed)
    held, human = {}, {}
    for v, g in gt.items():
        raters = g["substages_timestamps"]
        if float(g["f1_consis_avg"]) < 0.3 or len(raters) < 2:
            continue
        k = int(rng.integers(len(raters)))
        g2 = dict(g)
        g2["substages_timestamps"] = [x for i, x in enumerate(raters) if i != k]
        held[v], human[v] = g2, list(raters[k])
    return held, human


def evenly_spaced(gt, n):
    return {v: list(np.arange(1, n + 1) * float(g["video_duration"]) / (n + 1)) for v, g in gt.items()}


def grid(gt, k):
    return {v: list(np.arange(k, float(g["video_duration"]), k)) for v, g in gt.items()}


def _floor_pred(gt, spec):
    kind, x = spec
    return evenly_spaced(gt, x) if kind == "even" else grid(gt, x)


def normalized_score(gt, pred, tolerances=STRICT, floors=DEFAULT_FLOORS, seed=0, bootstrap=0):
    """(F1 - floor) / (human - floor) per tolerance, scored against the held-in
    raters. Returns {tolerance: value, "mean": value} and, with bootstrap > 0,
    95% intervals over videos."""
    held, human = held_out_human(gt, seed)
    C = {}
    for t in tolerances:
        C[t] = (video_counts(held, pred, t), video_counts(held, _floor_pred(held, floors[t]), t),
                video_counts(held, human, t))
    out = {t: (f1(m) - f1(fl)) / (f1(hu) - f1(fl)) for t, (m, fl, hu) in C.items()}
    out["mean"] = float(np.mean([out[t] for t in tolerances]))
    if bootstrap:
        rng = np.random.default_rng(seed)
        n = len(next(iter(C.values()))[0])
        draws = []
        for _ in range(bootstrap):
            b = rng.integers(0, n, n)
            draws.append(np.mean([(f1(m[b]) - f1(fl[b])) / (f1(hu[b]) - f1(fl[b])) for m, fl, hu in C.values()]))
        out["mean_ci95"] = (float(np.percentile(draws, 2.5)), float(np.percentile(draws, 97.5)))
    return out


def report(gt, pred, bootstrap=0):
    ns = normalized_score(gt, pred, bootstrap=bootstrap)
    return {
        "official_F1@0.05": official_f1(gt, pred, 0.05),
        "avg_F1@0.05:0.5": avg_f1(gt, pred),
        "rater_mean_F1@0.05": official_f1(gt, pred, 0.05, "mean"),
        "F1@0.02": official_f1(gt, pred, 0.02),
        "normalized_strict": ns,
        "no_video_reference": {
            "official_F1@0.05 (9 evenly spaced)": official_f1(gt, evenly_spaced(gt, 9), 0.05),
            "avg_F1 (grid 1.5 s)": avg_f1(gt, grid(gt, 1.5)),
        },
    }
