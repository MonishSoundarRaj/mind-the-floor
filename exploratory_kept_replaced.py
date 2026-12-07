"""EXPLORATORY, post hoc (written 2026-12-06, after the ActivityNet confirmatory result was seen): where does the
disagreement between the original (O) and TimeLens (C) label sets come from?

A re-annotation can change a benchmark in three ways, and this splits the queries accordingly:
  kept      queries whose text is identical in both label sets (same video): the re-annotation re-timed them;
  dropped   original queries with no identical-text counterpart in C;
  new       TimeLens queries with no identical-text counterpart in O.
For each part it reports the mean share of the video the labels cover, and Kendall's tau_b between model rankings
(mIoU and the length-free cIoU, same definitions and parse rule as prereg_v2_analysis.load):
  re-timing only    O labels vs C labels on the kept queries (each run's own answers, and the O run's answers scored
                    under both label sets, which removes any difference in model inputs between the two runs);
  query change      O labels on the kept queries vs O labels on the dropped ones, and C labels on kept vs new;
  whole sets        O on all its queries vs C on all its queries (the pre-registered comparison).
Pool: the pre-registered models that pass the exclusion rule on this benchmark (files_for).
Usage: python exploratory_kept_replaced.py <charades|activitynet> [root]   -> results/exploratory_kept_replaced_<b>.json
QVHighlights is refused until results/prereg_v2.json holds its pre-registered analysis (make_results.py runs that first).
"""

import json, os, sys
import numpy as np
from scipy.stats import kendalltau
from headline_full import ROOT, labels
from exploratory_labels import files_for
from prereg_v2_analysis import load


def mean_scores(path, L, keys):
    r = load(path, {k: L[k] for k in keys})
    return (100 * np.mean([r.get(k, (0.0, 0.0, 0.0))[0] for k in keys]),
            100 * np.mean([r.get(k, (0.0, 0.0, 0.0))[1] for k in keys]))


def share(L, keys):
    return 100 * np.mean([max(w[1] - w[0] for w in L[k]["wins"][:1]) / L[k]["d"] for k in keys])


def main():
    b = sys.argv[1]
    pre = json.load(open(os.path.join(ROOT, "results/prereg_v2.json")))
    if not pre.get(b, {}).get("primary"):
        sys.exit(f"{b}: no pre-registered analysis in results/prereg_v2.json yet; this exploratory split waits for it")
    root = sys.argv[2] if len(sys.argv) > 2 else os.path.join(ROOT, "results/aws")
    LO = labels(os.path.join(ROOT, f"gpu_kit/data/{b}-original.json"))
    LC = labels(os.path.join(ROOT, f"data/vtg/timelens/{b}-timelens.json"))
    kept = sorted(set(LO) & set(LC)); dropped = sorted(set(LO) - set(LC)); new = sorted(set(LC) - set(LO))
    F = files_for(b, root)
    models = sorted(m for m in {m for m, _ in F} if (m, "original") in F and (m, "timelens") in F)
    S = {}
    for m in models:
        fo, fc = F[(m, "original")], F[(m, "timelens")]
        S[m] = {"O_all": mean_scores(fo, LO, sorted(LO)), "C_all": mean_scores(fc, LC, sorted(LC)),
                "O_kept": mean_scores(fo, LO, kept), "C_kept": mean_scores(fc, LC, kept),
                "C_kept_Orun": mean_scores(fo, LC, kept),
                "O_dropped": mean_scores(fo, LO, dropped), "C_new": mean_scores(fc, LC, new)}

    def tau(a, c, i):
        return float(kendalltau([S[m][a][i] for m in models], [S[m][c][i] for m in models]).statistic)

    pairs = {"whole sets: O_all vs C_all": ("O_all", "C_all"),
             "re-timing only: O_kept vs C_kept (own runs)": ("O_kept", "C_kept"),
             "re-timing only: O_kept vs C_kept (O run under both)": ("O_kept", "C_kept_Orun"),
             "query change under O labels: O_kept vs O_dropped": ("O_kept", "O_dropped"),
             "query change under C labels: C_kept vs C_new": ("C_kept", "C_new"),
             "set change: O_all vs O_kept": ("O_all", "O_kept"),
             "set change: C_all vs C_kept": ("C_all", "C_kept")}
    out = {"benchmark": b, "note": "EXPLORATORY, post hoc (after the ActivityNet confirmatory result)",
           "models": models, "n": {"kept": len(kept), "dropped": len(dropped), "new": len(new)},
           "label_share_pct": {"O_kept": share(LO, kept), "C_kept": share(LC, kept),
                               "O_dropped": share(LO, dropped) if dropped else None,
                               "C_new": share(LC, new) if new else None},
           "tau": {k: {"mIoU": tau(a, c, 0), "cIoU": tau(a, c, 1)} for k, (a, c) in pairs.items()},
           "scores": {m: {k: [round(x, 2) for x in v] for k, v in S[m].items()} for m in models}}
    path = os.path.join(ROOT, f"results/exploratory_kept_replaced_{b}.json")
    json.dump(out, open(path, "w"), indent=1)
    print(f"{b}: {len(models)} models; kept {len(kept)}, dropped {len(dropped)}, new {len(new)}")
    print("  label share %: " + ", ".join(f"{k} {v:.1f}" for k, v in out["label_share_pct"].items() if v is not None))
    for k, v in out["tau"].items():
        print(f"  {k:55s} tau_b mIoU {v['mIoU']:+.2f}  cIoU {v['cIoU']:+.2f}")


if __name__ == "__main__":
    main()
