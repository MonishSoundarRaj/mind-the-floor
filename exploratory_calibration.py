"""EXPLORATORY (not pre-registered; added 2026-12-05). Four checks of the length correction on one benchmark, all on the
existing prediction files (no new model runs), all reported as Kendall's tau_b between the model rankings under the
original (O) and TimeLens (C) labels:
  1. sample efficiency: the one-factor-per-model correction fitted on N random videos, scored on all other videos
     (200 draws per N), so the scored videos never contribute to the fit;
  2. one factor vs two: lengths l -> a * l^b, cross-fitted on halves of the videos as in length_analysis.py;
  3. LABEL-FREE CONVENTION MATCHING (a proposed fix that needs no paired labels): rescale each model's predicted
     lengths so their median equals the label set's median moment length, a single published number per benchmark;
     a quantile-matching variant maps the whole predicted length distribution onto the label length distribution
     (tied lengths take the middle of their rank block); content-free predictors are scored the same way as a check
     that the matched score keeps a floor below every model;
  4. blind-proof queries: the ranking comparison restricted to queries no content-free predictor solves (neither the
     whole video nor a fixed window fitted on the other half of the videos reaches IoU 0.3).
Predictions keep their centre; rescaled windows are clipped to the video. Same parse rule as prereg_v2_analysis.
Usage: .venv/bin/python exploratory_calibration.py [dataset] [results root] -> results/exploratory_calibration_<dataset>.json
"""

import hashlib, json, os, sys
import numpy as np
from scipy.stats import kendalltau
from headline_full import ROOT, labels
from length_analysis import preds
from exploratory_labels import files_for
from prereg_v2_analysis import PREREG_MODELS

ALPHAS = np.exp(np.linspace(np.log(0.125), np.log(8.0), 121))
B_EXP = (0.5, 0.75, 1.0, 1.25, 1.5)
NS = (5, 10, 25, 50, 100, 250)


def iou_vec(s, e, wins):
    best = np.zeros_like(s)
    for gs, ge in wins:
        inter = np.clip(np.minimum(e, ge) - np.maximum(s, gs), 0, None)
        best = np.maximum(best, np.where(e > s, inter / (np.maximum(e, ge) - np.minimum(s, gs)), 0.0))
    return best


def window(c, l, d, clip=True):
    s, e = c - l / 2, c + l / 2
    return (np.maximum(0.0, s), np.minimum(d, e)) if clip else (s, e)


def tau(x, models):
    return float(kendalltau([x[(m, "O")] for m in models], [x[(m, "C")] for m in models]).statistic)


def main(name="charades", root=os.path.join(ROOT, "results/aws")):
    L = {"O": labels(os.path.join(ROOT, f"gpu_kit/data/{name}-original.json")),
         "C": labels(os.path.join(ROOT, f"data/vtg/timelens/{name}-timelens.json"))}
    F = files_for(name, root)
    models = sorted(m for m in PREREG_MODELS if (m, "original") in F and (m, "timelens") in F)
    keys = {s: list(L[s]) for s in L}
    half = {s: np.array([int(hashlib.md5(k[0].encode()).hexdigest(), 16) % 2 for k in keys[s]]) for s in L}
    P = {(m, s): preds(F[(m, {"O": "original", "C": "timelens"}[s])], L[s]) for m in models for s in L}
    gt_len = {s: np.array([L[s][k]["wins"][0][1] - L[s][k]["wins"][0][0] for k in keys[s]]) for s in L}

    def scores(m, s, lens_fn, clip=True):
        """Per-query IoU with each prediction's length replaced by lens_fn(length) (vectorised over a trailing axis)."""
        out = []
        for k in keys[s]:
            p, x = P[(m, s)].get(k), L[s][k]
            if not p:
                out.append(np.zeros(np.atleast_1d(lens_fn(np.array(1.0))).shape)); continue
            st, en = window(p[0], lens_fn(np.array(p[1], float)), x["d"], clip)
            out.append(iou_vec(np.atleast_1d(st), np.atleast_1d(en), x["wins"]))
        return np.array(out)

    res = {"dataset": name, "models": models}
    official = {(m, s): 100 * scores(m, s, lambda l: l, clip=False).mean() for m in models for s in L}
    res["tau_official_mIoU"] = tau(official, models)

    # grids: [query, alpha] (one factor) and [query, alpha, b] (two parameters)
    G = {(m, s): scores(m, s, lambda l: l * ALPHAS) for m in models for s in L}
    A2 = np.exp(np.linspace(np.log(0.125), np.log(8.0), 41))
    G2 = {(m, s): scores(m, s, lambda l: (A2[:, None] * np.power(np.maximum(l, 1e-3), np.array(B_EXP)[None, :])).ravel())
          for m in models for s in L}

    def crossfit(g, h):
        out = np.zeros(g.shape[0])
        for side in (0, 1):
            out[h == side] = g[h == side][:, g[h != side].mean(0).argmax()]
        return 100 * out.mean()

    res["tau_one_factor_crossfit"] = tau({ms: crossfit(G[ms], half[ms[1]]) for ms in G}, models)
    res["tau_two_param_crossfit"] = tau({ms: crossfit(G2[ms], half[ms[1]]) for ms in G2}, models)

    # 1. sample efficiency
    vids = sorted({k[0] for s in L for k in keys[s]})
    vidx = {s: np.array([vids.index(k[0]) for k in keys[s]]) for s in L}
    rng = np.random.default_rng(0)
    eff = {}
    for n in NS:
        ts = []
        for _ in range(200):
            cal = np.zeros(len(vids), bool); cal[rng.choice(len(vids), n, replace=False)] = True
            sc = {}
            for (m, s), g in G.items():
                c = cal[vidx[s]]
                a = g[c].mean(0).argmax() if c.any() else np.argmin(abs(ALPHAS - 1))
                sc[(m, s)] = g[~c][:, a].mean()
            ts.append(tau(sc, models))
        eff[n] = {"median": float(np.median(ts)), "q25": float(np.percentile(ts, 25)), "q75": float(np.percentile(ts, 75))}
    res["sample_efficiency"] = eff

    # 3. label-free convention matching
    med = {}
    for (m, s) in G:
        pl = np.array([v[1] for v in P[(m, s)].values() if v])
        med[(m, s)] = float(np.median(gt_len[s]) / np.median(pl))
    res["median_match_factor"] = {f"{m}|{s}": round(v, 3) for (m, s), v in med.items()}
    res["tau_median_match"] = tau({(m, s): 100 * scores(m, s, lambda l, a=med[(m, s)]: l * a).mean()
                                   for (m, s) in G}, models)
    qm = {}
    for (m, s) in G:
        pl = np.sort(np.array([v[1] for v in P[(m, s)].values() if v])); gl = np.sort(gt_len[s])
        fn = lambda l, pl=pl, gl=gl: np.quantile(gl, np.clip(((np.searchsorted(pl, l, side="left") + np.searchsorted(pl, l, side="right")) / 2) / len(pl), 0, 1))
        qm[(m, s)] = 100 * scores(m, s, fn).mean()
    res["tau_quantile_match"] = tau(qm, models)
    # the same with the length distribution taken from the other half of the videos only (no scored video contributes)
    qx = {}
    for (m, s_) in G:
        pl = np.sort(np.array([v[1] for v in P[(m, s_)].values() if v]))
        tot = np.zeros(len(keys[s_]))
        for side in (0, 1):
            gl = np.sort(gt_len[s_][half[s_] != side])
            fn = lambda l, pl=pl, gl=gl: np.quantile(gl, np.clip(((np.searchsorted(pl, l, side="left") + np.searchsorted(pl, l, side="right")) / 2) / len(pl), 0, 1))
            sc = scores(m, s_, fn)[:, 0]
            tot[half[s_] == side] = sc[half[s_] == side]
        qx[(m, s_)] = 100 * tot.mean()
    res["tau_quantile_match_crossfit"] = tau(qx, models)
    res["mIoU_quantile_match_crossfit"] = {f"{m}|{s_}": round(v, 1) for (m, s_), v in qx.items()}
    # content-free predictors under the same matching: the whole video, and the fixed window [0.2, 0.5] of the video
    cf = {}
    for cname, mk in (("whole video", lambda d: (d / 2, d)), ("fixed window [0.2, 0.5]", lambda d: (0.35 * d, 0.3 * d))):
        for s_ in L:
            Pz = {k: mk(L[s_][k]["d"]) for k in keys[s_]}
            pl = np.sort(np.array([v[1] for v in Pz.values()]))
            tot = np.zeros(len(keys[s_]))
            for side in (0, 1):
                gl = np.sort(gt_len[s_][half[s_] != side])
                for i, k in enumerate(keys[s_]):
                    if half[s_][i] != side:
                        continue
                    c, l = Pz[k]
                    q = ((np.searchsorted(pl, l, side="left") + np.searchsorted(pl, l, side="right")) / 2) / len(pl)
                    Ln = float(np.quantile(gl, min(1.0, q))); d = L[s_][k]["d"]
                    st, en = max(0.0, c - Ln / 2), min(d, c + Ln / 2)
                    tot[i] = iou_vec(np.array([st]), np.array([en]), L[s_][k]["wins"])[0] if en > st else 0.0
            cf[f"{cname}|{s_}"] = round(100 * tot.mean(), 1)
    res["content_free_quantile_match_crossfit"] = cf

    # 4. blind-proof queries
    hard = {}
    for s in L:
        d = np.array([L[s][k]["d"] for k in keys[s]])
        whole = np.array([max(min(e, L[s][k]["d"]) - max(st, 0) for st, e in L[s][k]["wins"]) / L[s][k]["d"] for k in keys[s]])
        grid = [(a, b) for a in np.arange(0, 1, 0.05) for b in np.arange(0.05, 1.0001, 0.05) if b > a]
        fw = np.array([[iou_vec(np.array([a * L[s][k]["d"]]), np.array([b * L[s][k]["d"]]), L[s][k]["wins"])[0]
                        for (a, b) in grid] for k in keys[s]])
        fixed = np.zeros(len(keys[s]))
        for side in (0, 1):
            h = half[s] == side
            fixed[h] = fw[h][:, fw[~h].mean(0).argmax()]
        hard[s] = (whole < 0.3) & (fixed < 0.3)
    one = np.argmin(abs(ALPHAS - 1))
    off_q = {(m, s): scores(m, s, lambda l: l, clip=False)[:, 0] for m in models for s in L}
    res["blind_proof"] = {"n": {s: int(hard[s].sum()) for s in L}, "n_all": {s: len(keys[s]) for s in L},
                          "tau_mIoU": tau({ms: 100 * off_q[ms][hard[ms[1]]].mean() for ms in off_q}, models),
                          "tau_mIoU_all": res["tau_official_mIoU"]}
    out = os.path.join(ROOT, f"results/exploratory_calibration_{name}.json")
    json.dump(res, open(out, "w"), indent=1)
    print(json.dumps({k: v for k, v in res.items() if k not in ("median_match_factor", "models")}, indent=1))


if __name__ == "__main__":
    main(*sys.argv[1:3])
