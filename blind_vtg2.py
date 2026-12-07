"""Blind baselines on three more temporal benchmarks video LLMs report on.
No video frame is read. Same predictors as blind_vtg.py.

NExT-GQA   grounded QA, test split; tuned on val (the only other grounded split).
           Metrics follow the paper: mIoU, IoU@0.3/0.5, mIoP, IoP@0.3/0.5,
           best-matching GT window per question.
ReXTime    val split (test GT is not released); tuned on train.
E.T. Bench TVG (Charades-STA, QVHighlights sources) and EPM (Ego4D-NLQ).
           E.T. Bench F1 = mean hit rate over IoU 0.1/0.3/0.5/0.7, first window only.
           Fixed windows are tuned on the source datasets' official train splits;
           Ego4D-NLQ train annotations are licensed, so EPM gets the whole video and
           untuned windows only.
"""

import csv, json, os
import numpy as np
from blind_vtg import charades, qvh, text_knn, best_window, D

def iou(p, g):
    inter = max(0.0, min(p[1], g[1]) - max(p[0], g[0]))
    union = max(p[1], g[1]) - min(p[0], g[0])
    return inter / union if union > 0 else 0.0


def iop(p, g):
    inter = max(0.0, min(p[1], g[1]) - max(p[0], g[0]))
    return inter / (p[1] - p[0]) if p[1] > p[0] else 0.0


def nextgqa(split):
    g = json.load(open(os.path.join(D, f"nextgqa/gsub_{split}.json")))
    q = {}
    with open(os.path.join(D, f"nextgqa/{split}.csv")) as f:
        for r in csv.DictReader(f):
            q[(r["video_id"], r["qid"])] = r["question"]
    out = []
    for vid, v in g.items():
        for qid, wins in v["location"].items():
            if (vid, qid) in q:
                out.append((q[(vid, qid)], float(v["duration"]), [[float(a), float(b)] for a, b in wins]))
    return out


def rextime(split):
    out = []
    for r in json.load(open(os.path.join(D, f"rextime/rextime_{split}.json"))):
        span = r.get("span")
        if span:
            spans = span if isinstance(span[0], list) else [span]
            out.append((r["question"], float(r["duration"]), [[float(a), float(b)] for a, b in spans]))
    return out


def etbench(task, source):
    out = []
    for r in json.load(open(os.path.join(D, "etbench/etbench_txt_v1.0.json"))):
        if r["task"] == task and r["source"] == source:
            t = json.loads(r["tgt"]) if isinstance(r["tgt"], str) else r["tgt"]
            out.append((r["q"], float(r["duration"]), [t]))
    return out


def grounding_scores(preds, data):
    best = [max(range(len(x[2])), key=lambda j: iou(p, x[2][j])) for p, x in zip(preds, data)]
    I = np.array([iou(p, x[2][j]) for p, x, j in zip(preds, data, best)])
    P = np.array([max(iop(p, g) for g in x[2]) for p, x in zip(preds, data)])
    return I, P


def rows(train, test, extra=None):
    out = {"whole video": [(0.0, x[1]) for x in test]}
    if train:
        a, b = best_window(train)
        out[f"best fixed window [{a:.2f},{b:.2f}]"] = [(a * x[1], b * x[1]) for x in test]
        out["text kNN (query + length)"] = text_knn(train, test)
    for name, (a, b) in (extra or {}).items():
        out[name] = [(a * x[1], b * x[1]) for x in test]
    return out


if __name__ == "__main__":
    va, te = nextgqa("val"), nextgqa("test")
    print(f"== NExT-GQA test ({len(te)} questions; tuned on val {len(va)})")
    for m, p in rows(va, te).items():
        I, P = grounding_scores(p, te)
        print(f"  {m:30s} mIoU {100*I.mean():5.1f}  IoU@0.3 {100*np.mean(I>=0.3):5.1f}  IoU@0.5 {100*np.mean(I>=0.5):5.1f}"
              f"  | mIoP {100*P.mean():5.1f}  IoP@0.3 {100*np.mean(P>=0.3):5.1f}  IoP@0.5 {100*np.mean(P>=0.5):5.1f}")

    tr, va = rextime("train"), rextime("val")
    print(f"\n== ReXTime val ({len(va)} questions; tuned on train {len(tr)})")
    for m, p in rows(tr, va).items():
        I, _ = grounding_scores(p, va)
        print(f"  {m:30s} mIoU {100*I.mean():5.1f}  R@0.3 {100*np.mean(I>=0.3):5.1f}  R@0.5 {100*np.mean(I>=0.5):5.1f}")

    print("\n== E.T. Bench (F1 = mean hit rate over IoU 0.1/0.3/0.5/0.7)")
    ch_train, _ = charades()
    qv_train, _ = qvh()
    for task, source, train in [("tvg", "charades_sta", ch_train), ("tvg", "qvhighlights", qv_train),
                                ("epm", "ego4d_nlq", None)]:
        test = etbench(task, source)
        extra = {"fixed window [0.00,0.10]": (0.0, 0.10), "fixed window [0.45,0.55]": (0.45, 0.55)} if train is None else None
        for m, p in rows(train, test, extra).items():
            I, _ = grounding_scores(p, test)
            f1 = np.mean([np.mean(I >= t) for t in (0.1, 0.3, 0.5, 0.7)])
            print(f"  {task}/{source:12s} {m:30s} F1 {100*f1:5.1f}  mIoU {100*I.mean():5.1f}  (n={len(test)})")
