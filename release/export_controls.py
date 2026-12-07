#!/usr/bin/env python3
"""Build the second public table of the Mind the Floor release: the exploratory control runs.

The main table (export_predictions.py) holds every model on the six full label sets. The paper also reports control
runs on 300-question subsets, and this script releases them per query, scored the same way:
  frames-shuffled, frames-black   open models under their usual protocol, frames shuffled in time or blacked out
                                   (blind sets: gpu_kit/make_blind_sets.py, original labels)
  frontier-frames, frontier-frames-shuffled
                                   Qwen3-VL-235B and Kimi K3.1 on Amazon Bedrock, 32 frames as images (exploratory_frontier.py)
  frontier-video                   Amazon Nova Pro and TwelveLabs Pegasus 1.5 on Amazon Bedrock, reading the video file
  pad-none, pad-black, pad-real    distractor padding (gpu_kit/make_padded_sets.py): the target clip alone, or inside
                                   black frames or unrelated videos; times are in the padded video
  protocol-swap                    ActivityNet sample of 1,001 original-label questions (gpu_kit/make_swap_set.py): the
                                   base model under each RL model's protocol and each RL model under the harness; the
                                   model column is the run folder ("<model>@<protocol>"), as exploratory_protocol_swaps.py
                                   reads it (the Charades swaps are rows of the main table)
Only complete runs are written (every question of the subset answered or explicitly rejected). The open models' runs
with frames in order on the same questions are rows of the main table.

Columns: model, hf_model_id, condition, benchmark, video_id, query_key, duration (of the video the model saw), offset
(where the original clip starts inside a padded video; 0 otherwise), pred_start, pred_end, parsed, iou, ciou, stop
(the frontier API's stop reason; "rejected" when it refused the input). As in the main table, query text and ground
truth are not written: join_labels.py-style joins on (video_id, query_key) with the official files; the ground truth of
a padded question is the official span plus offset.

Usage: .venv/bin/python release/export_controls.py [--runs results/aws] [--frontier results/frontier] [--out release]
       -> <out>/controls/controls.parquet, <out>/controls/summary.json, <out>/controls/summary.md
"""

import argparse, glob, json, os, sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
from export_predictions import MODELS, load_labels, nq, query_key, score_file  # noqa: E402

DATA = os.path.join(ROOT, "gpu_kit", "data")
BENCH = ("charades", "activitynet")
OPEN_CONDITIONS = {"blind-shuffled": ("frames-shuffled", "blind"), "blind-black": ("frames-black", "blind"),
                   "padnone": ("pad-none", "padnone"), "padblack": ("pad-black", "padblack"),
                   "padreal": ("pad-real", "padreal")}
FRONTIER = {"qwen3-vl-235b-a22b": ("Qwen3-VL-235B-A22B", "qwen.qwen3-vl-235b-a22b", "frames"),
            "moonshotai.kimi-k3.1": ("Kimi K3.1", "moonshotai.kimi-k3.1", "frames"),
            "amazon.nova-pro-v1_0": ("Amazon Nova Pro", "amazon.nova-pro-v1:0", "video"),
            "twelvelabs.pegasus-1-5-v1_0": ("TwelveLabs Pegasus 1.5", "twelvelabs.pegasus-1-5-v1:0", "video")}
COLS = ["model", "hf_model_id", "condition", "benchmark", "video_id", "query_key", "duration", "offset", "pred_start",
        "pred_end", "parsed", "iou", "ciou", "stop"]


def stops(path):
    out = {}
    for line in open(path):
        if line.strip():
            for key, v in json.loads(line).items():
                vid, q, _ = key.split(">>>")
                out[(os.path.splitext(vid)[0], nq(q))] = v.get("stop")
    return out


def rows_for(path, labels, orig, model, hf, condition, bench):
    rows, info = score_file(path, labels)
    if info["matched"] < len(labels):
        return None, info  # unfinished run: not released
    st = stops(path)
    out = []
    for r, (k, lab) in zip(rows, labels.items()):
        vid = k[0].split("__pad")[0]
        o = orig.get((vid, k[1]))
        offset = round(lab["wins"][0][0] - o["wins"][0][0], 3) if o and "__pad" in k[0] else 0.0
        out.append({"model": model, "hf_model_id": hf, "condition": condition, "benchmark": bench, "video_id": vid,
                    "query_key": query_key(lab["q"]), "duration": r["duration"], "offset": offset,
                    "pred_start": r["pred_start"], "pred_end": r["pred_end"], "parsed": r["parsed"],
                    "iou": r["iou"], "ciou": r["ciou"], "stop": st.get(k)})
    return out, info


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default=os.path.join(ROOT, "results", "aws"))
    ap.add_argument("--frontier", default=os.path.join(ROOT, "results", "frontier"))
    ap.add_argument("--out", default=HERE)
    a = ap.parse_args()
    orig = {b: load_labels(os.path.join(DATA, f"{b}-original.json")) for b in BENCH}
    jobs, skipped = [], []
    for b in BENCH:
        for ds, (cond, lab) in OPEN_CONDITIONS.items():
            lp = os.path.join(DATA, f"{b}-{lab}.json")
            if not os.path.exists(lp):
                continue
            best = {}
            for p in glob.glob(os.path.join(a.runs, "*", "*", f"{b}-{ds}.jsonl")):
                m = os.path.basename(os.path.dirname(p))
                if m not in best or os.path.getsize(p) > os.path.getsize(best[m]):
                    best[m] = p
            for m, p in sorted(best.items()):
                hf = MODELS[m][0] if m in MODELS else m
                jobs.append((p, lp, m, hf, cond, b))
        for m, (name, mid, mode) in FRONTIER.items():
            for suffix, cond in (("", f"frontier-{mode}"), ("-shuffled", f"frontier-{mode}-shuffled")):
                p = os.path.join(a.frontier, m, f"{b}-blind{suffix}.jsonl")
                if os.path.exists(p):
                    jobs.append((p, os.path.join(DATA, f"{b}-blind.json"), name, mid, cond, b))
        for p in sorted(glob.glob(os.path.join(a.runs, "*", "*@*", f"{b}-swap.jsonl"))):
            m = os.path.basename(os.path.dirname(p))
            if any(j[2] == m and j[4] == "protocol-swap" and j[5] == b for j in jobs):
                continue
            same = [q for q in glob.glob(os.path.join(a.runs, "*", m, f"{b}-swap.jsonl"))]
            p = max(same, key=os.path.getsize)
            base = m.split("@")[0]
            jobs.append((p, os.path.join(DATA, f"{b}-swap.json"), m, MODELS[base][0] if base in MODELS else base,
                         "protocol-swap", b))
    records, summary = [], []
    for p, lp, m, hf, cond, b in jobs:
        labels = load_labels(lp)
        rows, info = rows_for(p, labels, orig[b], m, hf, cond, b)
        if rows is None:
            skipped.append(f"{m} {cond} {b}: {info['matched']} of {len(labels)} answered")
            continue
        records += rows
        n = len(rows)
        summary.append({"model": m, "hf_model_id": hf, "condition": cond, "benchmark": b, "n": n,
                        "parsed_pct": 100 * sum(r["parsed"] for r in rows) / n,
                        "rejected": sum(r["stop"] == "rejected" for r in rows),
                        "mIoU": 100 * sum(r["iou"] for r in rows) / n, "cIoU": 100 * sum(r["ciou"] for r in rows) / n})
    out = os.path.join(a.out, "controls")
    os.makedirs(out, exist_ok=True)
    import pandas as pd
    df = pd.DataFrame.from_records(records, columns=COLS)
    for c in ("model", "hf_model_id", "condition", "benchmark", "stop"):
        df[c] = df[c].astype("category")
    df.to_parquet(os.path.join(out, "controls.parquet"), index=False, compression="zstd")
    json.dump({"note": "EXPLORATORY control runs; see the dataset card", "runs": summary, "not_released_incomplete": skipped},
              open(os.path.join(out, "summary.json"), "w"), indent=1)
    with open(os.path.join(out, "summary.md"), "w") as f:
        f.write("| Model | Condition | Benchmark | n | Parsed % | Rejected | mIoU | cIoU |\n|---|---|---|---|---|---|---|---|\n")
        for s in sorted(summary, key=lambda s: (s["benchmark"], s["condition"], s["model"])):
            f.write(f"| {s['model']} | {s['condition']} | {s['benchmark']} | {s['n']} | {s['parsed_pct']:.1f} | "
                    f"{s['rejected']} | {s['mIoU']:.1f} | {s['cIoU']:.1f} |\n")
    print(f"{len(records)} rows from {len(summary)} complete runs -> {out}/controls.parquet")
    for s in sorted(summary, key=lambda s: (s["benchmark"], s["condition"], s["model"])):
        print(f"  {s['benchmark']:11s} {s['condition']:26s} {s['model']:32s} mIoU {s['mIoU']:5.1f}  parsed {s['parsed_pct']:5.1f}%")
    for s in skipped:
        print("  not released (incomplete):", s)


if __name__ == "__main__":
    main()
