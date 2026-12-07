"""Build original-label versions of the TimeLens-Bench subsets on the same videos,
in TimeLens's JSON format ({video: {duration, spans, queries}}), so every model is
run on identical videos under original and refined labels. Also writes NExT-GQA
test in the same format (first window as `spans`, all windows kept in
`all_windows` for our own scorer), and the blind floors on each paired set.

Outputs: gpu_kit/data/{charades,activitynet,qvhighlights}-original.json,
         gpu_kit/data/nextgqa-test.json, gpu_kit/data/paired_floors.json
"""

import csv, json, os
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
V = os.path.join(ROOT, "data/vtg")
OUT = os.path.join(HERE, "data")
os.makedirs(OUT, exist_ok=True)

tl = {n: json.load(open(os.path.join(V, f"timelens/{n}-timelens.json"))) for n in ("charades", "activitynet", "qvhighlights")}
lengths = {}
for split in ("train", "test"):
    with open(os.path.join(V, f"charades_meta/Charades/Charades_v1_{split}.csv")) as f:
        lengths.update({r["id"]: float(r["length"]) for r in csv.DictReader(f)})

sets = {}
ch = {}
for r in pd.read_parquet(os.path.join(V, "charades_sta_test.parquet")).itertuples():
    vid = r.video[:-4]
    if vid in tl["charades"]:
        e = ch.setdefault(vid, {"duration": tl["charades"][vid]["duration"], "spans": [], "queries": []})
        e["spans"].append([round(float(r.timestamp[0]), 1), round(float(r.timestamp[1]), 1)])  # parquet stores float16
        e["queries"].append(r.caption)
sets["charades-original"] = ch

v2 = json.load(open(os.path.join(V, "anet/val_2.json")))
sets["activitynet-original"] = {vid: {"duration": v2[vid]["duration"], "spans": v2[vid]["timestamps"],
                                      "queries": [s.strip() for s in v2[vid]["sentences"]]}
                                for vid in tl["activitynet"]}

qv = {}
for l in open(os.path.join(V, "highlight_val_release.jsonl")):
    r = json.loads(l)
    if r["vid"] in tl["qvhighlights"]:
        e = qv.setdefault(r["vid"], {"duration": float(r["duration"]), "spans": [], "queries": [], "all_windows": []})
        e["spans"].append(r["relevant_windows"][0])
        e["all_windows"].append(r["relevant_windows"])
        e["queries"].append(r["query"])
sets["qvhighlights-original"] = qv

g = json.load(open(os.path.join(V, "nextgqa/gsub_test.json")))
q = {}
with open(os.path.join(V, "nextgqa/test.csv")) as f:
    for r in csv.DictReader(f):
        q[(r["video_id"], r["qid"])] = r["question"]
ng = {}
for vid, v in g.items():
    for qid, wins in v["location"].items():
        if (vid, qid) in q:
            e = ng.setdefault(vid, {"duration": float(v["duration"]), "spans": [], "queries": [], "all_windows": []})
            e["spans"].append(wins[0])
            e["all_windows"].append(wins)
            e["queries"].append(q[(vid, qid)])
sets["nextgqa-test"] = ng

for name, d in sets.items():
    json.dump(d, open(os.path.join(OUT, f"{name}.json"), "w"))


def floors(d, refined=None):
    """Whole-video mIoU and best fixed relative window (in hindsight) on a TimeLens-format set."""
    R = []
    for v in d.values():
        for s, e in v["spans"]:
            dur = float(v["duration"])
            s, e = max(0.0, float(s)) / dur, min(dur, float(e)) / dur
            if e > s:
                R.append((s, e))
    R = np.array(R)
    whole = 100 * float(np.mean(R[:, 1] - R[:, 0]))
    best = 0.0
    for a in np.arange(0, 0.96, 0.02):
        for b in np.arange(a + 0.04, 1.0001, 0.02):
            inter = np.clip(np.minimum(b, R[:, 1]) - np.maximum(a, R[:, 0]), 0, None)
            union = np.maximum(b, R[:, 1]) - np.minimum(a, R[:, 0])
            best = max(best, 100 * float(np.mean(inter / union)))
    return {"queries": int(len(R)), "videos": len(d), "whole_video_mIoU": round(whole, 1), "best_fixed_window_mIoU": round(best, 1)}


out = {}
for name in ("charades", "activitynet", "qvhighlights"):
    out[f"{name}-original (same videos)"] = floors(sets[f"{name}-original"])
    out[f"{name}-timelens"] = floors(tl[name])
out["nextgqa-test"] = floors(sets["nextgqa-test"])
json.dump(out, open(os.path.join(OUT, "paired_floors.json"), "w"), indent=1)
for k, v in out.items():
    print(f"{k:38s} {v}")
