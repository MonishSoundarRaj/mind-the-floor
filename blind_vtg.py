"""Blind baselines for video temporal grounding: no video frame is ever read.

Datasets (test / eval split; train split used only for tuning):
  Charades-STA  test 3,720 queries (lmms-eval copy); train from Charades-VTune;
                video lengths from the official Charades_v1 CSVs
  ActivityNet Captions  val_2 and val_1; train.json
  QVHighlights  val (GT public); train
Predictors, each outputs one window per query:
  whole video         [0, D], no tuning
  best fixed window   one relative window [a, b], tuned on train for mean IoU
  text kNN            TF-IDF over train queries, the median relative window of
                      the 50 nearest; uses the query words and D only
Metrics: R@1 at IoU 0.3 / 0.5 / 0.7 and mIoU (QVHighlights: IoU with the best
matching GT window; HIT@1 for highlights with a fixed clip position).
"""

import csv, json, os, re
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer

ROOT = os.path.dirname(os.path.abspath(__file__))
D = os.path.join(ROOT, "data/vtg")


def lengths(split):
    with open(os.path.join(D, f"charades_meta/Charades/Charades_v1_{split}.csv")) as f:
        return {r["id"]: float(r["length"]) for r in csv.DictReader(f)}


def charades():
    lt, lv = lengths("train"), lengths("test")
    train = []
    for item in json.load(open(os.path.join(D, "charades_train_v2.json"))):
        vid = os.path.basename(item["video"])[:-4]
        for qa in item["QA"]:
            q = re.search(r"query '(.*)' in the video", qa["q"])
            a = re.findall(r"(\d+(?:\.\d+)?)", qa["a"])
            if q and len(a) >= 2 and vid in lt:
                train.append((q.group(1), lt[vid], [[float(a[0]), float(a[1])]]))
    test = []
    for r in pd.read_parquet(os.path.join(D, "charades_sta_test.parquet")).itertuples():
        vid = r.video[:-4]
        if vid in lv:
            s, e = (float(x) for x in r.timestamp)
            test.append((r.caption, lv[vid], [[s, min(e, lv[vid])]]))
    return train, {"test": test}


def anet():
    def load(name):
        out = []
        for v in json.load(open(os.path.join(D, "anet", name))).values():
            for (s, e), q in zip(v["timestamps"], v["sentences"]):
                out.append((q.strip(), float(v["duration"]), [[float(s), float(e)]]))
        return out
    return load("train.json"), {"val_2": load("val_2.json"), "val_1": load("val_1.json")}


def qvh():
    def load(name):
        out = []
        for l in open(os.path.join(D, name)):
            r = json.loads(l)
            out.append((r["query"], float(r["duration"]), r["relevant_windows"], r))
        return out
    return load("highlight_train_release.jsonl"), {"val": load("highlight_val_release.jsonl")}


def iou(p, g):
    inter = max(0.0, min(p[1], g[1]) - max(p[0], g[0]))
    union = max(p[1], g[1]) - min(p[0], g[0])
    return inter / union if union > 0 else 0.0


def score(preds, data):
    ious = np.array([max(iou(p, g) for g in x[2]) for p, x in zip(preds, data)])
    return {"R@0.3": 100 * np.mean(ious >= 0.3), "R@0.5": 100 * np.mean(ious >= 0.5),
            "R@0.7": 100 * np.mean(ious >= 0.7), "mIoU": 100 * ious.mean()}


def rel(x):
    s, e = x[2][0]
    return s / x[1], e / x[1]


def best_window(train):
    R = np.array([rel(x) for x in train])
    best, bv = (0.0, 1.0), -1
    for a in np.arange(0, 0.96, 0.02):
        for b in np.arange(a + 0.04, 1.0001, 0.02):
            inter = np.clip(np.minimum(b, R[:, 1]) - np.maximum(a, R[:, 0]), 0, None)
            union = np.maximum(b, R[:, 1]) - np.minimum(a, R[:, 0])
            v = np.mean(inter / union)
            if v > bv:
                best, bv = (a, b), v
    return best


def text_knn(train, test, k=50):
    vec = TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True)
    A = vec.fit_transform([x[0] for x in train])
    B = vec.transform([x[0] for x in test])
    R = np.array([rel(x) for x in train])
    preds = []
    for i in range(B.shape[0]):
        sims = (A @ B[i].T).toarray().ravel()
        nn = np.argpartition(-sims, k)[:k]
        s, e = np.median(R[nn, 0]), np.median(R[nn, 1])
        if e <= s:
            e = min(1.0, s + 0.05)
        preds.append((s * test[i][1], e * test[i][1]))
    return preds


def qvh_hit1(train, test):
    """Highlight HIT@1 with one fixed relative clip position, chosen on train."""
    def rated(r):
        ids = json.loads(r["relevant_clip_ids"]) if isinstance(r["relevant_clip_ids"], str) else r["relevant_clip_ids"]
        sc = json.loads(r["saliency_scores"]) if isinstance(r["saliency_scores"], str) else r["saliency_scores"]
        return dict(zip(ids, sc))

    def hit(pos, data):
        hs = []
        for x in data:
            r = x[3]
            n = int(float(r["duration"]) // 2)
            c = min(n - 1, int(pos * n))
            m = rated(r)
            hs.append(np.mean([1.0 if c in m and m[c][k] >= 4 else 0.0 for k in range(3)]))
        return 100 * np.mean(hs)
    best = max(np.arange(0.0, 1.0, 0.02), key=lambda p: hit(p, train))
    return best, hit(best, test)


if __name__ == "__main__":
    for name, loader in [("Charades-STA", charades), ("ActivityNet Captions", anet), ("QVHighlights", qvh)]:
        train, tests = loader()
        a, b = best_window(train)
        print(f"\n== {name}: {len(train)} train queries; best fixed window on train = [{a:.2f}, {b:.2f}] of the video")
        for split, test in tests.items():
            rows = {
                "whole video": [(0.0, x[1]) for x in test],
                "best fixed window": [(a * x[1], b * x[1]) for x in test],
                "text kNN (query + length)": text_knn(train, test),
            }
            for m, p in rows.items():
                s = score(p, test)
                print(f"  {split:6s} {m:28s} R@0.3 {s['R@0.3']:5.1f}  R@0.5 {s['R@0.5']:5.1f}  R@0.7 {s['R@0.7']:5.1f}  mIoU {s['mIoU']:5.1f}   (n={len(test)})")
        if name == "QVHighlights":
            pos, h = qvh_hit1(train, tests["val"])
            print(f"  val    fixed clip at {pos:.2f} of the video   HIT@1 {h:.1f}")
