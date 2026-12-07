"""EXPLORATORY (not pre-registered; added 2026-12-05): does the reordering also hold for the metrics most grounding
papers report, recall at fixed IoU thresholds (R@0.3, R@0.5, R@0.7), and does removing length fix it there too?
For each pre-registered model and label set: R@m = share of queries whose best-window IoU is at least m, and the same
with cIoU (the ground-truth length moved to the predicted centre). Reports Kendall's tau_b between the O and C model
rankings for each metric, with a video-bootstrap 95% interval. Same parse rule and best-window rule as
prereg_v2_analysis.py. Labels and original-label / TimeLens-label predictions of each model.
Usage: .venv/bin/python exploratory_recall.py [dataset] [results root]  -> results/exploratory_recall_<dataset>.json
"""

import json, os, sys
import numpy as np
from scipy.stats import kendalltau
from headline_full import ROOT, labels, iou
from exploratory_labels import files_for, spans
from prereg_v2_analysis import PREREG_MODELS, ciou

THRESH = (0.3, 0.5, 0.7)


def per_query(P, L):
    """{query: (best IoU, best cIoU)}; unparsed answers score 0."""
    out = {}
    for k, g in L.items():
        p = P.get(k)
        out[k] = (max(iou(p, w) for w in g["wins"]), max(ciou(p, w, g["d"]) for w in g["wins"])) if p else (0.0, 0.0)
    return out


def main(name="charades", root=os.path.join(ROOT, "results/aws"), boot=1000):
    L = {"original": labels(os.path.join(ROOT, f"gpu_kit/data/{name}-original.json")),
         "timelens": labels(os.path.join(ROOT, f"data/vtg/timelens/{name}-timelens.json"))}
    F = files_for(name, root)
    models = sorted(m for m in PREREG_MODELS if (m, "original") in F and (m, "timelens") in F)
    Q = {(m, s): per_query(spans(F[(m, s)], L[s]), L[s]) for m in models for s in L}
    vids = {s: sorted({k[0] for k in L[s]}) for s in L}
    allv = sorted(set(vids["original"]) | set(vids["timelens"]))
    vidx = {v: i for i, v in enumerate(allv)}
    keys = {s: list(L[s]) for s in L}
    kv = {s: np.array([vidx[k[0]] for k in keys[s]]) for s in L}
    A = {(m, s): np.array([Q[(m, s)][k] for k in keys[s]]) for m in models for s in L}  # queries x (iou, ciou)

    def score(w, metric, col):
        """Per model and label set: video-weighted R@m (metric = threshold) or mean (metric = None)."""
        out = {}
        for s in L:
            ww = w[kv[s]]
            for m in models:
                x = A[(m, s)][:, col]
                v = (x >= metric) if metric is not None else x
                out[(m, s)] = float(np.sum(ww * v) / np.sum(ww))
        return out

    rng = np.random.default_rng(0)
    res = {"dataset": name, "models": models, "metrics": {}}
    for metric in (*THRESH, None):
        for col, kind in ((0, "IoU"), (1, "cIoU")):
            lab = (f"R@{metric}" if metric is not None else "mean") + f" ({kind})"
            s1 = score(np.ones(len(allv)), metric, col)
            tau = kendalltau([s1[(m, "original")] for m in models], [s1[(m, "timelens")] for m in models]).statistic
            bt = []
            for _ in range(boot):
                w = np.bincount(rng.integers(0, len(allv), len(allv)), minlength=len(allv)).astype(float)
                sb = score(w, metric, col)
                bt.append(kendalltau([sb[(m, "original")] for m in models], [sb[(m, "timelens")] for m in models]).statistic)
            res["metrics"][lab] = {"tau_O_C": float(tau), "ci95": [float(np.nanpercentile(bt, 2.5)), float(np.nanpercentile(bt, 97.5))],
                                   "O": {m: round(100 * s1[(m, "original")], 1) for m in models},
                                   "C": {m: round(100 * s1[(m, "timelens")], 1) for m in models}}
            print(f"{lab:16s} tau_b(O, C) {tau:+.2f}  [{res['metrics'][lab]['ci95'][0]:+.2f}, {res['metrics'][lab]['ci95'][1]:+.2f}]")
    out = os.path.join(ROOT, f"results/exploratory_recall_{name}.json")
    json.dump(res, open(out, "w"), indent=1)
    print("wrote", out)


if __name__ == "__main__":
    main(*sys.argv[1:3])
