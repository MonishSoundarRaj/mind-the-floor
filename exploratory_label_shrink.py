"""EXPLORATORY (not pre-registered; user request 2026-12-05): is the reordering specific to TimeLens's labels, or does
any change of length convention do it? Keep the ORIGINAL labels and each model's ORIGINAL-label predictions, change
only every annotated moment's length by a factor f around its own centre (clipped to the video), re-score, and compare
the model ranking with the unchanged original labels and with the TimeLens labels.
Fixed factors plus two matched to each benchmark's labels (computed from labels only): the ratio of the TimeLens to the
original median moment length ("median") and of their mean share of the video ("share"). On Charades these are 0.423
and 0.685 (0.43 matches the median on the identical-text questions, 3 s vs 7 s); on ActivityNet 0.193 and 0.551.
Same parse rule and best-window IoU as prereg_v2_analysis.
Usage: .venv/bin/python exploratory_label_shrink.py [dataset] [results root]   -> results/exploratory_label_shrink_<dataset>.json
"""

import json, os, sys
import numpy as np
from scipy.stats import kendalltau
from headline_full import ROOT, labels, iou
from exploratory_labels import files_for, spans
from prereg_v2_analysis import PREREG_MODELS

FACTORS = [1.5, 1.25, 1.0, 0.85, 0.685, 0.6, 0.5, 0.43, 0.3, 0.2, 0.15]


def scale(w, f, d):
    c, h = (w[0] + w[1]) / 2, (w[1] - w[0]) * f / 2
    return (max(0.0, c - h), min(d, c + h))


def matched(O, C):
    first = lambda L: [(v["wins"][0][1] - v["wins"][0][0], (v["wins"][0][1] - v["wins"][0][0]) / v["d"]) for v in L.values()]
    o, c = np.array(first(O)), np.array(first(C))
    return {"median": round(float(np.median(c[:, 0]) / np.median(o[:, 0])), 3),
            "share": round(float(c[:, 1].mean() / o[:, 1].mean()), 3)}


def main(name="charades", root=os.path.join(ROOT, "results/aws")):
    O = labels(os.path.join(ROOT, f"gpu_kit/data/{name}-original.json"))
    M = matched(O, labels(os.path.join(ROOT, f"data/vtg/timelens/{name}-timelens.json")))
    F = files_for(name, root)
    models = sorted(m for (m, lab) in F if lab == "original" and m in PREREG_MODELS)
    P = {m: spans(F[(m, "original")], O) for m in models}
    L = json.load(open(os.path.join(ROOT, "results/length_analysis.json")))[name]["per_model"]
    c_rank = [L[m]["C"]["mIoU"] for m in models]
    res = {"models": models, "n_queries": len(O), "matched": M, "factors": {}}
    base = None
    for f in sorted(set(FACTORS) | set(M.values()), reverse=True):
        miou = []
        for m in models:
            s = [max((iou(P[m][k], scale(w, f, O[k]["d"])) for w in O[k]["wins"]), default=0.0) if P[m].get(k) else 0.0
                 for k in O]
            miou.append(100 * float(np.mean(s)))
        if f == 1.0:
            base = miou
        res["factors"][f] = {"mIoU": dict(zip(models, miou))}
    for f, r in res["factors"].items():
        v = [r["mIoU"][m] for m in models]
        r["tau_vs_original"] = kendalltau(base, v).statistic
        r["tau_vs_timelens"] = kendalltau(c_rank, v).statistic
        r["rank"] = {m: int(i) for i, m in zip(np.argsort(np.argsort(-np.array(v))) + 1, models)}
    out = os.path.join(ROOT, f"results/exploratory_label_shrink_{name}.json")
    json.dump(res, open(out, "w"), indent=1)
    short = {m: m.split("-")[0][:10] + ("-" + m.split("-")[1][:3] if m.startswith(("TimeLens", "Time-R1")) else "")
             for m in models}
    print(f"{name}: {len(O)} queries, original-label predictions; tau_b of the model ranking")
    print(f"{'factor':>7} {'vs orig':>8} {'vs TimeLens':>12}   ranks: " + " ".join(f"{short[m]:>11}" for m in models))
    for f, r in res["factors"].items():
        print(f"{f:>7} {r['tau_vs_original']:>8.2f} {r['tau_vs_timelens']:>12.2f}          " +
              " ".join(f"{r['rank'][m]:>11}" for m in models))
    print(f"{'TimeLens labels':>21}{'':>8}" + "          " + " ".join(
        f"{int(i):>11}" for i in np.argsort(np.argsort(-np.array(c_rank))) + 1))
    print("wrote", out)


if __name__ == "__main__":
    main(*sys.argv[1:])
