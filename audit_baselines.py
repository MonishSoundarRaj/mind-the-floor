"""Content-free baselines under the official GEBD protocol.

`official_f1` is a line-by-line port of StanLei52/GEBD Challenge_eval_Code/eval.py
(threshold = rel_dis x duration, greedy GT->nearest-detection matching, best
rater per video, counts summed over videos, videos with f1_consis_avg < 0.3
skipped). `agg="mean"` is the only change we add: it averages the per-rater
counts instead of keeping the best rater.

Every baseline reads only the clip duration. Parameters are tuned on the
Kinetics-GEBD train split and reported on val; HMDB-GEBD has no split, so it
reports both the K400-train setting and a 2-fold tune.
"""

import os, pickle
import numpy as np

ROOT = os.path.dirname(os.path.abspath(__file__))
EXP = os.path.join(ROOT, "data/gebd_official/export")


def load_gt(name):
    with open(os.path.join(EXP, name), "rb") as f:
        return pickle.load(f, encoding="latin1")


def official_f1(gt, pred, threshold=0.05, agg="max", max_raters=None):
    tp_all = num_pos_all = num_det_all = 0.0
    for vid in gt:
        g = gt[vid]
        if float(g["f1_consis_avg"]) < 0.3:
            continue
        raters = g["substages_timestamps"]
        if max_raters:
            raters = raters[:max_raters]
        dur = float(g["video_duration"])
        det = [d for d in pred.get(vid, []) if 0 <= d <= dur]
        if not det:
            num_pos_all += len(raters[0])
            continue
        num_det_all += len(det)
        tps, poss, f1s = [], [], []
        for gts in raters:
            off = np.abs(np.subtract.outer(np.asarray(gts, float), np.asarray(det, float)))
            tp = 0
            for i in range(len(gts)):
                if off.shape[1] == 0:
                    break
                j = int(np.argmin(off[i]))
                if off[i, j] <= threshold * dur:
                    tp += 1
                    off = np.delete(off, j, 1)
            npos = len(gts)
            rec = 1 if npos == 0 else tp / npos
            prec = tp / len(det)
            f1s.append(0 if rec + prec == 0 else 2 * rec * prec / (rec + prec))
            tps.append(tp)
            poss.append(npos)
        if agg == "max":
            b = int(np.argmax(f1s))
            tp_all += tps[b]
            num_pos_all += poss[b]
        else:
            tp_all += np.mean(tps)
            num_pos_all += np.mean(poss)
    rec = 1 if num_pos_all == 0 else tp_all / num_pos_all
    prec = 0 if num_det_all == 0 else tp_all / num_det_all
    return 0 if rec + prec == 0 else 2 * rec * prec / (rec + prec)


def grid(gt, k, phase=1.0):
    return {v: list(np.arange(k * phase, float(g["video_duration"]), k)) for v, g in gt.items()}


def even_n(gt, n):
    return {v: list(np.arange(1, n + 1) * float(g["video_duration"]) / (n + 1)) for v, g in gt.items()}


def random_n(gt, n, seed=0):
    rng = np.random.default_rng(seed)
    out = {}
    for v, g in gt.items():
        d = float(g["video_duration"])
        lo = min(0.3, d / 2)
        out[v] = sorted(rng.uniform(lo, max(d - 0.3, lo), n))
    return out


def tune(gt, make, params):
    scores = {p: official_f1(gt, make(gt, p)) for p in params}
    best = max(scores, key=scores.get)
    return best, scores


if __name__ == "__main__":
    tr = load_gt("k400_mr345_train_min_change_duration0.3.pkl")
    va = load_gt("k400_mr345_val_min_change_duration0.3.pkl")
    hm = load_gt("hmdb_mr345_min_change_duration0.3.pkl")
    ks = [0.75, 0.9, 1.0, 1.1, 1.25, 1.5]
    ns = [3, 4, 5, 6, 7, 8, 9, 10, 12]

    print("== Kinetics-GEBD (tuned on train, scored on val; official F1@0.05) ==")
    k, _ = tune(tr, grid, ks)
    n, _ = tune(tr, even_n, ns)
    nr, _ = tune(tr, random_n, ns)
    rows = [
        (f"grid every {k}s", grid(va, k)),
        (f"grid every {k}s, half-step phase", grid(va, k, 0.5)),
        (f"{n} evenly spaced per clip", even_n(va, n)),
        (f"{nr} uniformly random per clip (seed 0)", random_n(va, nr)),
    ]
    for name, pred in rows:
        print(f"  {name:40s} F1 {official_f1(va, pred):.4f}   rater-mean F1 {official_f1(va, pred, agg='mean'):.4f}")
    rs = [official_f1(va, random_n(va, nr, s)) for s in range(5)]
    print(f"  random over 5 seeds: {np.mean(rs):.4f} +- {np.std(rs):.4f}")

    print("\n== Threshold sweep for the grid baseline on val ==")
    g = grid(va, k)
    th = np.round(np.arange(0.05, 0.51, 0.05), 2)
    f = [official_f1(va, g, t) for t in th]
    print("  " + "  ".join(f"{t:.2f}:{x:.3f}" for t, x in zip(th, f)) + f"   avg {np.mean(f):.4f}")

    print("\n== How much the best-rater rule adds (grid on val) ==")
    for r in range(1, 6):
        print(f"  best of first {r} rater(s): F1 {official_f1(va, g, max_raters=r):.4f}")

    print("\n== HMDB-GEBD ==")
    print(f"  grid every {k}s (K400-train setting)     F1 {official_f1(hm, grid(hm, k)):.4f}")
    print(f"  {n} evenly spaced (K400-train setting)   F1 {official_f1(hm, even_n(hm, n)):.4f}")
    keys = sorted(hm)
    rng = np.random.default_rng(0)
    perm = rng.permutation(len(keys))
    folds = [{keys[i]: hm[keys[i]] for i in perm[::2]}, {keys[i]: hm[keys[i]] for i in perm[1::2]}]
    kk = [0.25, 0.4, 0.5, 0.6, 0.75, 1.0]
    for make, params, label in [(grid, kk, "grid every k s"), (even_n, [1, 2, 3, 4, 5, 6], "N evenly spaced")]:
        out = []
        for a in (0, 1):
            p, _ = tune(folds[a], make, params)
            out.append((p, official_f1(folds[1 - a], make(folds[1 - a], p))))
        print(f"  {label:20s} 2-fold: picks {[o[0] for o in out]}  F1 {np.mean([o[1] for o in out]):.4f}")
    durs = np.array([float(v["video_duration"]) for v in hm.values()])
    print(f"  HMDB-GEBD clips {len(hm)}, median duration {np.median(durs):.1f}s")
