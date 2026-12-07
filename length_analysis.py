"""EXPLORATORY (not pre-registered; suggested in review round 1, 2026-12-04). Length analyses on the AWS predictions.

1. Length recalibration: keep each prediction's centre and multiply its length by one factor per model and label set,
   fitted on half of the videos (2-fold cross-fitting) to maximise mIoU, scored on the other half. It needs no
   ground-truth length at test time, only a label-set-specific scalar, so it is a usable fix where cIoU is a diagnostic.
   Question: does Kendall's tau_b(O, C) of the recalibrated mIoU ranking approach the cIoU ranking's?
2. Length error: mean |log(predicted length / ground-truth length)| per model and set.
3. Hedging: the factor that maximises mIoU on O for each model (alpha*). A model whose predicted lengths already sit
   at alpha* ~ 1 is "length-optimal" given its centre errors; alpha* < 1 means it predicts longer than IoU rewards.
Usage: python3 length_analysis.py [results/aws] > results/length_analysis.txt (also writes results/length_analysis.json)
"""

import glob, hashlib, itertools, json, os, sys
import numpy as np
from scipy.stats import kendalltau
from headline_full import ROOT, labels, nq, iou
from prereg_v2_analysis import PREREG_MODELS

ALPHAS = np.exp(np.linspace(np.log(0.125), np.log(8.0), 121))  # includes exactly 1.0 (index 60)


def preds(path, L):
    """{key: (centre, length) or None}, best file of a model/set as in the pre-registered analysis."""
    out = {}
    for line in open(path):
        for key, v in json.loads(line).items():
            vid, q, _ = key.split(">>>")
            k = (os.path.splitext(vid)[0], nq(q))
            if k not in L:
                continue
            ts = v.get("timestamps") or []
            p = ts[0] if ts and ts[0][0] < ts[0][1] and ts[0][0] < L[k]["d"] else None  # as prereg_v2_analysis.load
            out[k] = ((p[0] + p[1]) / 2, p[1] - p[0]) if p else None
    return out


def scaled_iou(cl, a, x, clip=False):
    if cl is None:
        return 0.0
    c, l = cl  # unclipped: alpha = 1 is exactly the official (pre-registered) mIoU
    s, e = c - a * l / 2, c + a * l / 2
    if clip:  # a deployable fix would also keep the interval inside the video
        s, e = max(0.0, s), min(x["d"], e)
    return max(iou((s, e), w) for w in x["wins"]) if e > s else 0.0


def analyse(name, root):
    O_L = labels(os.path.join(ROOT, f"gpu_kit/data/{name}-original.json"))
    C_L = labels(os.path.join(ROOT, f"data/vtg/timelens/{name}-timelens.json"))
    from exploratory_labels import files_for  # same file choice and pre-registered exclusion as the other analyses
    files = files_for(name, root)
    models = sorted(m for m in PREREG_MODELS if (m, "original") in files and (m, "timelens") in files)
    half = lambda k: int(hashlib.md5(k[0].encode()).hexdigest(), 16) % 2  # split by video
    res = {}
    for m in models:
        r = {}
        for lab, L in (("O", O_L), ("C", C_L)):
            P = preds(files[(m, {"O": "original", "C": "timelens"}[lab])], L)
            keys = list(L)
            grid = np.array([[scaled_iou(P.get(k), a, L[k]) for a in ALPHAS] for k in keys])  # [query, alpha]
            gridc = np.array([[scaled_iou(P.get(k), a, L[k], clip=True) for a in ALPHAS] for k in keys])
            h = np.array([half(k) for k in keys])
            def crossfit(g):
                out = np.zeros(len(keys))
                for side in (0, 1):  # fit on the other half, score this half
                    out[h == side] = g[h == side, g[h != side].mean(0).argmax()]
                return out
            recal, recalc = crossfit(grid), crossfit(gridc)
            a_star = ALPHAS[grid.mean(0).argmax()]
            le = [abs(np.log(P[k][1] / max(1e-6, max(w[1] - w[0] for w in L[k]["wins"])))) for k in keys
                  if P.get(k) and P[k][1] > 0]
            one = np.argmin(abs(ALPHAS - 1))
            r[lab] = {"mIoU": 100 * grid[:, one].mean(), "mIoU_clip": 100 * gridc[:, one].mean(),
                      "mIoU_recal": 100 * recal.mean(), "mIoU_recal_clip": 100 * recalc.mean(),
                      "alpha_star": float(a_star), "log_len_err": float(np.mean(le))}
        res[m] = r
    tau = lambda key: kendalltau([res[m]["O"][key] for m in models], [res[m]["C"][key] for m in models]).statistic
    return {"models": models, "per_model": res, "tau_O_C_mIoU": tau("mIoU"), "tau_O_C_clip": tau("mIoU_clip"),
            "tau_O_C_recal": tau("mIoU_recal"), "tau_O_C_recal_clip": tau("mIoU_recal_clip")}


def main():
    root = sys.argv[1] if len(sys.argv) > 1 else os.path.join(ROOT, "results/aws")
    out = {}
    for name in ("charades", "activitynet", "qvhighlights"):
        r = analyse(name, root)
        out[name] = r
        if len(r["models"]) < 3:
            print(name, "fewer than 3 complete models"); continue
        print(f"\n{name}: {len(r['models'])} models | tau_b(O,C): mIoU {r['tau_O_C_mIoU']:+.2f}; clipped to the video "
              f"{r['tau_O_C_clip']:+.2f}; length-recalibrated {r['tau_O_C_recal']:+.2f}; recalibrated and clipped "
              f"{r['tau_O_C_recal_clip']:+.2f}")
        print(f"{'model':34s} {'O mIoU':>7s} {'O recal':>8s} {'C mIoU':>7s} {'C recal':>8s} {'a*(O)':>6s} {'a*(C)':>6s} "
              f"{'|logL| O':>8s} {'|logL| C':>8s}")
        for m in sorted(r["models"], key=lambda m: -r["per_model"][m]["O"]["mIoU"]):
            o, c = r["per_model"][m]["O"], r["per_model"][m]["C"]
            print(f"{m:34s} {o['mIoU']:7.1f} {o['mIoU_recal']:8.1f} {c['mIoU']:7.1f} {c['mIoU_recal']:8.1f} "
                  f"{o['alpha_star']:6.2f} {c['alpha_star']:6.2f} {o['log_len_err']:8.2f} {c['log_len_err']:8.2f}")
    json.dump(out, open(os.path.join(ROOT, "results/length_analysis.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
