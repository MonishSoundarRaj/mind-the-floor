#!/usr/bin/env python3
"""Add ground-truth windows to the released prediction table from the official annotation files.

The release does not redistribute ground truth (see DATASHEET.md). This script rebuilds the six label sets exactly as
the paper did and joins them to the table on (benchmark, label_set, video_id, query_key). It then recomputes IoU and
cIoU from the joined windows and checks them against the released scores.

Official files (download them yourself, under their own licences):
  --timelens-dir  folder with charades-timelens.json, activitynet-timelens.json, qvhighlights-timelens.json
                  (Hugging Face dataset TencentARC/TimeLens-Bench)
  --charades-sta  Charades-STA test annotations: charades_sta_test.txt ("<video> <start> <end>##<sentence>" per line)
                  from the Charades-STA release, or a Parquet copy with columns video, caption, timestamp
  --anet-val2     ActivityNet Captions val_2.json
  --qvh-val       QVHighlights highlight_val_release.jsonl (moment_detr repository, data/)
Any file may be left out; rows of label sets that need it keep empty ground-truth columns.

How the original-label sets were built (same videos as TimeLens-Bench):
  charades-original     Charades-STA test queries on the TimeLens-Bench Charades videos; spans rounded to 0.1 s;
                        durations taken from charades-timelens.json.
  activitynet-original  ActivityNet Captions val_2 captions on the TimeLens-Bench ActivityNet videos; text stripped.
  qvhighlights-original QVHighlights val queries on the TimeLens-Bench QVHighlights videos; all relevant windows kept
                        (scores use the best window).

Usage:
  python3 join_labels.py --table predictions/predictions.parquet --timelens-dir <dir> --charades-sta <file> \
      --anet-val2 <file> --qvh-val <file> --out predictions_with_gt.parquet
Output: the table plus gt_windows (JSON list of [start, end]), gt_start and gt_end (first window), and the query text
when the table was exported without it.
"""

import argparse, gzip, hashlib, json, os, re, sys

# SHA-256 of the files the paper used. A different file is allowed but reported, since scores may then differ.
EXPECTED_SHA256 = {
    "charades-timelens.json": "03fce0f6ae7471d7bbaa0e9b86aaee3688d54884aac81a959fd37c4fc7d1cefd",
    "activitynet-timelens.json": "75ef9a1c5c62532b6436aa9004cf051fccac9f712b16a9a2dc6c90e7e70f3061",
    "qvhighlights-timelens.json": "a7f70291a531eaee6efde598c0a1674f0fef05c0a57a01aa3a1f5fb30390189d",
    "val_2.json": "08fe56568bc92dd02a6150fe1094457a5f2ac72975b8778a922bc9a65aa7f0e9",
    "highlight_val_release.jsonl": "f668a1eaea156ec5315e14718999cea043a8cf948d3cafbd8e8d655318c3cd02",
}

nq = lambda q: re.sub(r"\s+", " ", q).strip().strip(".").strip()


def query_key(q):
    return hashlib.sha1(nq(q).encode("utf-8")).hexdigest()[:16]


def iou(p, g):
    i = max(0.0, min(p[1], g[1]) - max(p[0], g[0])); u = max(p[1], g[1]) - min(p[0], g[0])
    return i / u if u > 0 else 0.0


def ciou(p, g, d):
    c, L = (p[0] + p[1]) / 2, g[1] - g[0]
    return iou((max(0.0, c - L / 2), min(d, c + L / 2)), g)


def check_hash(path):
    name = os.path.basename(path)
    if name in EXPECTED_SHA256:
        h = hashlib.sha256(open(path, "rb").read()).hexdigest()
        if h != EXPECTED_SHA256[name]:
            print(f"note: {name} differs from the file the paper used (sha256 {h[:12]}...)", file=sys.stderr)


def to_keys(sets):
    """{(video, query_key): (query, windows, duration)} from TimeLens-format {video: {duration, spans, queries}}."""
    out = {}
    for v, x in sets.items():
        wins = x.get("all_windows") or [[s] for s in x["spans"]]
        for q, w in zip(x["queries"], wins):
            out[(v, query_key(q))] = (q.strip(), [[float(a), float(b)] for a, b in w], float(x["duration"]))
    return out


def charades_rows(path):
    if path.endswith(".parquet"):
        import pandas as pd
        for r in pd.read_parquet(path).itertuples():
            yield os.path.splitext(r.video)[0], float(r.timestamp[0]), float(r.timestamp[1]), r.caption
    else:
        for line in open(path, encoding="utf-8"):
            if "##" in line:
                head, sent = line.rstrip("\n").split("##", 1)
                vid, s, e = head.split()
                yield vid, float(s), float(e), sent


def build_sets(a):
    """{label set name: TimeLens-format {video: {duration, spans, queries[, all_windows]}}} for the files given."""
    tl, sets = {}, {}
    for b in ("charades", "activitynet", "qvhighlights"):
        p = os.path.join(a.timelens_dir, f"{b}-timelens.json") if a.timelens_dir else None
        if p and os.path.exists(p):
            check_hash(p)
            tl[b] = json.load(open(p))
            sets[f"{b}-timelens"] = tl[b]
    if a.charades_sta and "charades" in tl:
        ch = {}
        for vid, s, e, sent in charades_rows(a.charades_sta):
            if vid in tl["charades"]:
                x = ch.setdefault(vid, {"duration": tl["charades"][vid]["duration"], "spans": [], "queries": []})
                x["spans"].append([round(s, 1), round(e, 1)])
                x["queries"].append(sent)
        sets["charades-original"] = ch
    if a.anet_val2 and "activitynet" in tl:
        check_hash(a.anet_val2)
        v2 = json.load(open(a.anet_val2))
        sets["activitynet-original"] = {v: {"duration": v2[v]["duration"], "spans": v2[v]["timestamps"],
                                            "queries": [s.strip() for s in v2[v]["sentences"]]}
                                        for v in tl["activitynet"] if v in v2}
    if a.qvh_val and "qvhighlights" in tl:
        check_hash(a.qvh_val)
        qv = {}
        for line in open(a.qvh_val):
            r = json.loads(line)
            if r["vid"] in tl["qvhighlights"]:
                x = qv.setdefault(r["vid"], {"duration": float(r["duration"]), "spans": [], "queries": [],
                                             "all_windows": []})
                x["spans"].append(r["relevant_windows"][0])
                x["all_windows"].append(r["relevant_windows"])
                x["queries"].append(r["query"])
        sets["qvhighlights-original"] = qv
    return sets


def build(a):
    """{label set name: keyed labels} for the label sets whose files were given."""
    return {k: to_keys(v) for k, v in build_sets(a).items()}


def read_table(path):
    import pandas as pd
    if path.endswith(".parquet"):
        return pd.read_parquet(path)
    with gzip.open(path, "rt", encoding="utf-8") if path.endswith(".gz") else open(path, encoding="utf-8") as f:
        return pd.DataFrame([json.loads(l) for l in f])


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--table", required=True)
    ap.add_argument("--timelens-dir"); ap.add_argument("--charades-sta")
    ap.add_argument("--anet-val2"); ap.add_argument("--qvh-val")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    df = read_table(a.table)
    for c in ("benchmark", "label_set"):
        df[c] = df[c].astype(str)
    labels = build(a)
    wins, gs, ge, queries, ok_iou, ok_ciou, missing = [], [], [], [], 0, 0, 0
    for r in df.itertuples(index=False):
        hit = labels.get(f"{r.benchmark}-{r.label_set}", {}).get((r.video_id, r.query_key))
        if hit is None:
            wins.append(None); gs.append(None); ge.append(None); queries.append(r.query); missing += 1
            continue
        q, W, d = hit
        wins.append(json.dumps(W)); gs.append(W[0][0]); ge.append(W[0][1])
        queries.append(r.query if isinstance(r.query, str) and r.query else q)
        p = (r.pred_start, r.pred_end) if r.parsed else None
        ok_iou += abs((max(iou(p, w) for w in W) if p else 0.0) - r.iou) < 1e-9
        ok_ciou += abs((max(ciou(p, w, d) for w in W) if p else 0.0) - r.ciou) < 1e-9
    df["query"], df["gt_windows"], df["gt_start"], df["gt_end"] = queries, wins, gs, ge
    n = len(df) - missing
    print(f"joined {n} of {len(df)} rows; IoU reproduced on {ok_iou} of {n}, cIoU on {ok_ciou} of {n}")
    if missing:
        print(f"{missing} rows have no ground truth (label file not given, or a different file version)")
    if a.out.endswith(".parquet"):
        df.to_parquet(a.out, index=False)
    else:
        with gzip.open(a.out, "wt", encoding="utf-8") if a.out.endswith(".gz") else open(a.out, "w") as f:
            for rec in df.to_dict("records"):
                f.write(json.dumps(rec, ensure_ascii=False, default=str) + "\n")
    return 0 if ok_iou == n and ok_ciou == n else 1


if __name__ == "__main__":
    sys.exit(main())
