"""EXPLORATORY answer-type breakdown (2026-12-06; CPU only, from the saved predictions): what do the models output?

Per model and run (original-label run scored against the original labels, TimeLens-label run against the TimeLens
labels), over all queries of the benchmark:
  unusable       no span, zero or negative length, or starting at or after the video end (the pre-registered rule);
  hedge          a usable span covering at least 90% of the video (close to predicting the whole video);
  starts_at_0    a usable span starting within the first 2% of the video;
  modal_span     share of usable spans equal to the model's most common span (rounded to the second): a template habit;
  median_share   median predicted share of the video;
  rho_length     Spearman correlation between predicted and annotated length (does the answer follow the moment?);
  rho_centre     Spearman correlation between predicted and annotated centre, both as a share of the video.
The labels' own rate of moments starting in the first 2% and their median share are reported next to them.
The pre-registered models that pass the exclusion rule on the benchmark, plus the excluded ones, flagged.
Usage: python exploratory_answer_types.py <charades|activitynet> [root]   -> results/exploratory_answer_types_<b>.json
QVHighlights is refused until results/prereg_v2.json holds its pre-registered analysis.
"""

import collections, json, os, sys
import numpy as np
from scipy.stats import spearmanr
from headline_full import ROOT, labels, nq
from exploratory_labels import files_for, excluded_models


def answers(path, L):
    """{key: first [start, end] pair or None} for the keys of L, last line wins (as the loader)."""
    out = {}
    for line in open(path):
        for k, v in json.loads(line).items():
            vid, q, _ = k.split(">>>")
            key = (os.path.splitext(vid)[0], nq(q))
            if key in L:
                ts = v.get("timestamps") or []
                try:
                    out[key] = (float(ts[0][0]), float(ts[0][1])) if ts else None
                except (TypeError, ValueError, IndexError):
                    out[key] = None
    return out


def breakdown(A, L):
    n = len(L)
    use, why = [], collections.Counter()
    for k, x in L.items():
        p = A.get(k)
        if p is None:
            why["no span" if k in A else "no answer"] += 1
        elif p[0] >= p[1]:
            why["zero or negative length"] += 1
        elif p[0] >= x["d"]:
            why["starts at or after the end"] += 1
        else:
            use.append((k, p))
    d = {k: L[k]["d"] for k, _ in use}
    share = np.array([(p[1] - p[0]) / d[k] for k, p in use])
    spans = collections.Counter((round(p[0]), round(p[1])) for _, p in use)
    top, top_n = spans.most_common(1)[0] if spans else ((None, None), 0)
    g = [L[k]["wins"][0] for k, _ in use]
    return {"n": n, "unusable_pct": 100 * (n - len(use)) / n, "unusable_why": dict(why),
            "hedge_pct": 100 * float(np.mean(share >= 0.9)) if use else None,
            "starts_at_0_pct": 100 * float(np.mean([p[0] <= 0.02 * d[k] for k, p in use])) if use else None,
            "modal_span": list(top), "modal_span_pct": 100 * top_n / len(use) if use else None,
            "median_share": float(np.median(share)) if use else None,
            "rho_length": float(spearmanr([p[1] - p[0] for _, p in use], [w[1] - w[0] for w in g]).statistic) if use else None,
            "rho_centre": float(spearmanr([(p[0] + p[1]) / 2 / d[k] for k, p in use],
                                          [(w[0] + w[1]) / 2 / d[k] for (k, _), w in zip(use, g)]).statistic) if use else None}


def main():
    b = sys.argv[1]
    root = sys.argv[2] if len(sys.argv) > 2 else os.path.join(ROOT, "results/aws")
    pre = json.load(open(os.path.join(ROOT, "results/prereg_v2.json")))
    if not pre.get(b, {}).get("primary"):
        sys.exit(f"{b}: no pre-registered analysis in results/prereg_v2.json yet")
    L = {"original": labels(os.path.join(ROOT, f"gpu_kit/data/{b}-original.json")),
         "timelens": labels(os.path.join(ROOT, f"data/vtg/timelens/{b}-timelens.json"))}
    F = files_for(b, root, include_excluded=True)
    bad = excluded_models(b, F)
    base = {lab: {"starts_at_0_pct": 100 * float(np.mean([x["wins"][0][0] <= 0.02 * x["d"] for x in L[lab].values()])),
                  "median_share": float(np.median([(x["wins"][0][1] - x["wins"][0][0]) / x["d"] for x in L[lab].values()]))}
            for lab in L}  # the labels' own rates, to read the models' habits against
    out = {"benchmark": b, "note": "EXPLORATORY answer-type breakdown", "labels": base, "models": {}}
    for (m, lab), f in sorted(F.items()):
        out["models"].setdefault(m, {"excluded_by_prereg_rule": m in bad})[lab] = breakdown(answers(f, L[lab]), L[lab])
    json.dump(out, open(os.path.join(ROOT, f"results/exploratory_answer_types_{b}.json"), "w"), indent=1)
    print(f"{b}: labels " + "; ".join(f"{k}: starts at 0 {v['starts_at_0_pct']:.1f}%, median share {v['median_share']:.2f}" for k, v in base.items()))
    print(f"{b}: unusable / hedge / starts at 0 / modal span (% of usable) / median share / rho length / rho centre")
    for m, r in out["models"].items():
        for lab in ("original", "timelens"):
            x = r.get(lab)
            if x:
                print(f"  {m[:28]:28s} {lab[:4]} {x['unusable_pct']:5.1f} {x['hedge_pct']:5.1f} {x['starts_at_0_pct']:5.1f} "
                      f"{x['modal_span_pct']:5.1f} {str(tuple(x['modal_span'])):>10s} {x['median_share']:.2f} "
                      f"{x['rho_length']:+.2f} {x['rho_centre']:+.2f}{'  [excluded]' if r['excluded_by_prereg_rule'] else ''}")


if __name__ == "__main__":
    main()
