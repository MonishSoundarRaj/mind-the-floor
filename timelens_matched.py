"""Kept-query check of the re-annotation (Section 3, "Re-annotation lowers the floor"; Figure fig:relabel right panel).
Pairs each original query with a TimeLens query of the same video, one-to-one, greedily by TF-IDF cosine similarity
(at least 0.3), and reports the whole-video floor (each query scored against its best window, as models are) on the
paired queries under each label set. Labels only; no predictions. Writes results/timelens_matched.json.
Usage: .venv/bin/python timelens_matched.py [--min-sim 0.3]
"""

import argparse, json, os
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from headline_full import ROOT, labels, iou

NAMES = ("charades", "activitynet", "qvhighlights")


def floor(L, keys):
    return 100 * float(np.mean([max(iou((0, L[k]["d"]), w) for w in L[k]["wins"]) for k in keys]))


def match(O, C, min_sim):
    vec = TfidfVectorizer(ngram_range=(1, 2)).fit([k[1] for k in O] + [k[1] for k in C])
    by_vid = {}
    for k in O:
        by_vid.setdefault(k[0], ([], []))[0].append(k)
    for k in C:
        by_vid.setdefault(k[0], ([], []))[1].append(k)
    pairs = []
    for v, (ko, kc) in by_vid.items():
        if not ko or not kc:
            continue
        S = (vec.transform([k[1] for k in ko]) @ vec.transform([k[1] for k in kc]).T).toarray()
        cand = sorted(((S[i, j], i, j) for i in range(len(ko)) for j in range(len(kc)) if S[i, j] >= min_sim), reverse=True)
        used_o, used_c = set(), set()
        for s, i, j in cand:
            if i not in used_o and j not in used_c:
                used_o.add(i); used_c.add(j); pairs.append((ko[i], kc[j]))
    return pairs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--min-sim", type=float, default=0.3)
    a = ap.parse_args()
    res = {}
    for name in NAMES:
        O = labels(os.path.join(ROOT, f"gpu_kit/data/{name}-original.json"))
        C = labels(os.path.join(ROOT, f"data/vtg/timelens/{name}-timelens.json"))
        P = match(O, C, a.min_sim)
        res[name] = {"matched_pairs": len(P),
                     "whole_video_floor_original": round(floor(O, [p[0] for p in P]), 1),
                     "whole_video_floor_timelens": round(floor(C, [p[1] for p in P]), 1),
                     "mean_IoU_original_vs_timelens_window": round(100 * float(np.mean(
                         [iou(O[o]["wins"][0], C[c]["wins"][0]) for o, c in P])), 1)}
        print(name, res[name])
    json.dump(res, open(os.path.join(ROOT, "results/timelens_matched.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
