"""Re-score released GEBD predictions next to content-free baselines and a
human reference, under the official metric and stricter variants, with
bootstrap intervals over videos.

DDM-Net (CVPR 2022): released per-frame scores (result.pkl), turned into
boundaries with the authors' tools/post_process.py rule (scope 5, threshold 0.53).
"""

import os, pickle
import numpy as np
from audit_baselines import load_gt, grid, even_n

ROOT = os.path.dirname(os.path.abspath(__file__))


def per_video_counts(gt, pred, threshold=0.05, agg="max"):
    """Official eval.py logic, but returning (tp, det, pos) per eligible video."""
    rows = []
    for vid in gt:
        g = gt[vid]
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
            rows.append((tps[b], len(det), poss[b]))
        else:
            rows.append((np.mean(tps), len(det), np.mean(poss)))
    return np.array(rows, float)


def f1_from(c):
    tp, nd, npos = c.sum(0)
    p = tp / nd if nd else 0.0
    r = tp / npos if npos else 1.0
    return 0.0 if p + r == 0 else 2 * p * r / (p + r)


def boot(counts, n=1000, seed=0):
    rng = np.random.default_rng(seed)
    m = len(next(iter(counts.values())))
    idx = rng.integers(0, m, size=(n, m))
    return {k: np.array([f1_from(c[i]) for i in idx]) for k, c in counts.items()}


def ddm_predictions(gt):
    with open(os.path.join(ROOT, "data/published/ddm/result.pkl"), "rb") as f:
        res = pickle.load(f, encoding="latin1")
    out = {}
    for vid, r in res.items():
        if vid not in gt:
            continue
        s = np.asarray(r["scores"])
        idx = np.asarray(r["frame_idx"])
        keep = []
        for i in range(2, len(s) - 3):
            if s[i] < 0.53:
                continue
            win = s[max(0, i - 5): i + 6]
            if s[i] == win.max() and (win == s[i]).sum() == 1:
                keep.append(idx[i])
        out[vid] = list(np.asarray(keep) / float(gt[vid]["fps"]))
    return out


def loo(gt, seed=0):
    rng = np.random.default_rng(seed)
    held, human = {}, {}
    for vid, g in gt.items():
        raters = g["substages_timestamps"]
        if float(g["f1_consis_avg"]) < 0.3 or len(raters) < 2:
            continue
        r = int(rng.integers(len(raters)))
        g2 = dict(g)
        g2["substages_timestamps"] = [x for i, x in enumerate(raters) if i != r]
        held[vid] = g2
        human[vid] = list(raters[r])
    return held, human


if __name__ == "__main__":
    gt = load_gt("k400_mr345_val_min_change_duration0.3.pkl")
    preds = {"DDM-Net (CVPR'22, released)": ddm_predictions(gt),
             "grid every 1.0 s (no video)": grid(gt, 1.0),
             "9 evenly spaced (no video)": even_n(gt, 9)}
    print(f"DDM-Net predictions for {len(preds['DDM-Net (CVPR' + chr(39) + '22, released)'])} val videos; "
          f"mean count {np.mean([len(v) for v in preds['DDM-Net (CVPR' + chr(39) + '22, released)'].values()]):.2f}")

    print("\n== All 5 raters (official setting), F1 with bootstrap 95% CI over videos ==")
    for th, agg in [(0.05, "max"), (0.05, "mean"), (0.02, "max"), (0.02, "mean")]:
        counts = {k: per_video_counts(gt, p, th, agg) for k, p in preds.items()}
        bs = boot(counts, n=500)
        line = "  ".join(f"{k.split(' (')[0]} {f1_from(c):.3f} [{np.percentile(bs[k], 2.5):.3f},{np.percentile(bs[k], 97.5):.3f}]"
                         for k, c in counts.items())
        print(f"  Rel.Dis {th:.2f} {'best-rater' if agg == 'max' else 'rater-mean'}: {line}")
    th = np.round(np.arange(0.05, 0.51, 0.05), 2)
    for k, p in preds.items():
        print(f"  Avg F1 (0.05:0.5) {k}: {np.mean([f1_from(per_video_counts(gt, p, t)) for t in th]):.3f}")

    print("\n== Human reference: one rater held out per clip; everyone scored on the other raters ==")
    held, human = loo(gt)
    allp = dict(preds)
    allp["human (held-out rater)"] = human
    for t in [0.05, 0.02]:
        s = {k: f1_from(per_video_counts(held, p, t)) for k, p in allp.items()}
        g0, h0 = s["grid every 1.0 s (no video)"], s["human (held-out rater)"]
        print(f"  Rel.Dis {t:.2f}: " + "  ".join(f"{k.split(' (')[0]} {v:.3f}" for k, v in s.items()))
        for k, v in s.items():
            print(f"     share of the grid-to-human gap closed by {k.split(' (')[0]}: {(v - g0) / (h0 - g0):+.2f}")
