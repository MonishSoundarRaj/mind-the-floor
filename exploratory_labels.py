"""EXPLORATORY analyses declared in paper/PREREGISTRATION_v2_ADDENDUM_2026-12-04.md (section 5), for any benchmark with
at least 3 complete pre-registered models. Same parse rule and IoU as prereg_v2_analysis.load.

  identical_text : queries whose normalised text is identical in O and C for the same video (only the label timing
                   differs); tau_b(O, C) under mIoU and cIoU on that subset.
  no_oracle      : length-free variants that need no ground-truth length, tau_b(O, C) for each:
                   fixed_share  - a window of 25% of the video at the predicted centre (clipped),
                   centre       - 1 - |predicted centre - true centre| / D,
                   length_only  - the predicted length placed at the true centre (isolates length).
  ciou_floor     : best constant relative centre (hindsight), cIoU on O and on C.
  label_dose     : how differently the two label sets rank length conventions, from labels alone: windows of a
                   constant share s (grid) at the true centre, tau_b(O, C) over the s grid.
Usage: python3 exploratory_labels.py [results/aws]  -> results/exploratory_labels.json and a printed summary
"""

import glob, json, os, sys
import numpy as np
from scipy.stats import kendalltau
from headline_full import ROOT, labels, nq, iou
from prereg_v2_analysis import PREREG_MODELS, ciou

SHARES = np.round(np.arange(0.05, 0.951, 0.05), 2)


def files_for(name, root, include_excluded=False):
    """{(model, label set): largest prediction file} for the pre-registered models. Models the pre-registered rule
    excludes (under 95% usable answers on either label set, as prereg_v2_analysis.py) are left out, so every
    exploratory analysis uses the same pool as the confirmatory one; include_excluded=True keeps them (the
    completeness gate in make_results.py reports them)."""
    out = {}
    for f in glob.glob(os.path.join(root, "*", "*", f"{name}-*.jsonl")):
        m, lab = os.path.basename(os.path.dirname(f)), os.path.basename(f)[:-6].split("-")[-1]
        if m in PREREG_MODELS and lab in ("original", "timelens"):
            if (m, lab) not in out or os.path.getsize(f) > os.path.getsize(out[(m, lab)]):
                out[(m, lab)] = f
    if include_excluded:
        return out
    bad = excluded_models(name, out)
    return {k: f for k, f in out.items() if k[0] not in bad}


def excluded_models(name, F):
    """Models with under 95% usable answers on either label set: the pre-registered exclusion (added 2026-12-06,
    before any ActivityNet or QVHighlights output was scored, after MiMo-VL fell under it on ActivityNet)."""
    L = {"original": labels(os.path.join(ROOT, f"gpu_kit/data/{name}-original.json")),
         "timelens": labels(os.path.join(ROOT, f"data/vtg/timelens/{name}-timelens.json"))}
    return {m for (m, lab), f in F.items()
            if sum(v is not None for v in spans(f, L[lab]).values()) / len(L[lab]) < 0.95}


def spans(path, L):
    """{key: (start, end) or None} with the pre-registered parse rule."""
    out = {}
    for line in open(path):
        for key, v in json.loads(line).items():
            vid, q, _ = key.split(">>>")
            k = (os.path.splitext(vid)[0], nq(q))
            if k in L:
                ts = v.get("timestamps") or []
                out[k] = tuple(ts[0]) if ts and ts[0][0] < ts[0][1] and ts[0][0] < L[k]["d"] else None
    return out


def scores(P, L, keys):
    """Per-query arrays: iou, ciou, fixed_share, centre, length_only (0 when unparsed)."""
    r = {k: [] for k in ("iou", "ciou", "fixed_share", "centre", "length_only")}
    for k in keys:
        p, x = P.get(k), L[k]
        d, W = x["d"], x["wins"]
        if p is None:
            for v in r.values():
                v.append(0.0)
            continue
        c, l = (p[0] + p[1]) / 2, p[1] - p[0]
        g = max(W, key=lambda w: iou(p, w))  # the matched window, as in the official best-window rule
        gc = (g[0] + g[1]) / 2
        r["iou"].append(max(iou(p, w) for w in W))
        r["ciou"].append(max(ciou(p, w, d) for w in W))
        fs = (max(0.0, c - 0.125 * d), min(d, c + 0.125 * d))
        r["fixed_share"].append(max(iou(fs, w) for w in W))
        r["centre"].append(1 - abs(c - gc) / d)
        r["length_only"].append(max(iou((wc - l / 2, wc + l / 2), w) for w in W for wc in [(w[0] + w[1]) / 2]))
    return {k: 100 * np.mean(v) for k, v in r.items()}


def analyse(name, root):
    O_L = labels(os.path.join(ROOT, f"gpu_kit/data/{name}-original.json"))
    C_L = labels(os.path.join(ROOT, f"data/vtg/timelens/{name}-timelens.json"))
    F = files_for(name, root)
    models = sorted(m for m in PREREG_MODELS if (m, "original") in F and (m, "timelens") in F)
    if len(models) < 3:
        return {"note": "fewer than 3 complete models"}
    PO = {m: spans(F[(m, "original")], O_L) for m in models}
    PC = {m: spans(F[(m, "timelens")], C_L) for m in models}
    tau = lambda a, b: float(kendalltau(a, b).statistic)
    res = {"models": models}

    full_O = {m: scores(PO[m], O_L, list(O_L)) for m in models}
    full_C = {m: scores(PC[m], C_L, list(C_L)) for m in models}
    res["no_oracle"] = {k: {"tau_O_C": tau([full_O[m][k] for m in models], [full_C[m][k] for m in models]),
                            "O": {m: full_O[m][k] for m in models}, "C": {m: full_C[m][k] for m in models}}
                        for k in ("iou", "ciou", "fixed_share", "centre", "length_only")}

    same = sorted(set(O_L) & set(C_L))
    sO = {m: scores(PO[m], O_L, same) for m in models}
    sC = {m: scores(PC[m], C_L, same) for m in models}
    ident = sum(PO[m].get(k) == PC[m].get(k) for m in models for k in same) / max(1, len(models) * len(same))
    res["identical_text"] = {"n_queries": len(same), "share_of_identical_predictions": ident,
                             "tau_O_C_mIoU": tau([sO[m]["iou"] for m in models], [sC[m]["iou"] for m in models]),
                             "tau_O_C_cIoU": tau([sO[m]["ciou"] for m in models], [sC[m]["ciou"] for m in models]),
                             "mIoU_O": {m: sO[m]["iou"] for m in models}, "mIoU_C": {m: sC[m]["iou"] for m in models}}

    def ciou_floor(L):
        best = (0.0, None)
        for c in np.arange(0.02, 0.99, 0.01):
            v = 100 * np.mean([max(ciou((c * x["d"], c * x["d"]), w, x["d"]) for w in x["wins"]) for x in L.values()])
            best = max(best, (v, round(float(c), 2)))
        return {"best_constant_centre": best[1], "cIoU": best[0]}
    res["ciou_floor"] = {"O": ciou_floor(O_L), "C": ciou_floor(C_L)}

    def dose(L):
        return [100 * np.mean([max(iou((wc - s * x["d"] / 2, wc + s * x["d"] / 2), w)
                                   for w in x["wins"] for wc in [(w[0] + w[1]) / 2]) for x in L.values()])
                for s in SHARES]
    dO, dC = dose(O_L), dose(C_L)
    res["label_dose"] = {"tau_O_C": tau(dO, dC), "best_share_O": float(SHARES[int(np.argmax(dO))]),
                         "best_share_C": float(SHARES[int(np.argmax(dC))])}
    return res


def main():
    root = sys.argv[1] if len(sys.argv) > 1 else os.path.join(ROOT, "results/aws")
    out = {b: analyse(b, root) for b in ("charades", "activitynet", "qvhighlights")}
    json.dump(out, open(os.path.join(ROOT, "results/exploratory_labels.json"), "w"), indent=1)
    for b, r in out.items():
        if "note" in r:
            print(b, r["note"]); continue
        it = r["identical_text"]
        print(f"\n{b}: {len(r['models'])} models")
        print(f"  identical-text queries: n={it['n_queries']}, identical predictions {it['share_of_identical_predictions']:.0%}; "
              f"tau_b(O,C) mIoU {it['tau_O_C_mIoU']:+.2f}, cIoU {it['tau_O_C_cIoU']:+.2f}")
        print("  tau_b(O,C) on all queries: " + ", ".join(f"{k} {v['tau_O_C']:+.2f}" for k, v in r["no_oracle"].items()))
        print(f"  cIoU floor (constant centre, hindsight): O {r['ciou_floor']['O']['cIoU']:.1f} at "
              f"{r['ciou_floor']['O']['best_constant_centre']}, C {r['ciou_floor']['C']['cIoU']:.1f} at "
              f"{r['ciou_floor']['C']['best_constant_centre']}")
        ld = r["label_dose"]
        print(f"  label-only dose: tau_b(O,C) over constant shares {ld['tau_O_C']:+.2f}; IoU-best share O {ld['best_share_O']}, "
              f"C {ld['best_share_C']}")


if __name__ == "__main__":
    main()
