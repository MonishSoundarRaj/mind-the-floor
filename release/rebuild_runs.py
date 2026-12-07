#!/usr/bin/env python3
"""Turn the released prediction table back into the files the paper's analysis code reads, so a fresh clone of the
repository can rerun make_results.py and get the paper's numbers.

Writes, under --root (default: the repository root):
  gpu_kit/data/<benchmark>-original.json and data/vtg/timelens/<benchmark>-timelens.json
      the six label sets, rebuilt from the official files exactly as join_labels.py does;
  results/aws/hf/<model>/<benchmark>-<label set>.jsonl
      one line per answered query in the TimeLens harness format,
      {"<video>.mp4>>><query>>>><span>": {"timestamps": [[start, end]] or [], "answers": <raw answer>}}.
      The analysis code reads only the first [start, end] pair and applies the parse rule itself, so the released
      first pair is written as it was, valid or not.

  results/aws/hf/<model>@<protocol>/activitynet-swap.jsonl and gpu_kit/data/activitynet-swap.json   (with --controls)
      the exploratory ActivityNet protocol swaps from the controls table, and their 1,001-question sample
      (gpu_kit/make_swap_set.py, seed 0, from the rebuilt ActivityNet original labels).

Then: python make_results.py --no-sync   (it scores only benchmarks where every pre-registered run is complete).

The table must come from release/export_predictions.py; the query text comes from the table if it was exported with
--with-query-text, otherwise from the official files through query_key (as join_labels.py does).

Usage (official files downloaded under their own licences; see join_labels.py for where to get them):
  python release/rebuild_runs.py --table predictions/predictions.parquet --timelens-dir <dir> \
      --charades-sta <file> --anet-val2 <file> --qvh-val <file>
"""

import argparse, json, math, os, sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from join_labels import build_sets, query_key, read_table  # noqa: E402


def missing(x):
    return x is None or (isinstance(x, float) and math.isnan(x))


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--table", required=True)
    ap.add_argument("--timelens-dir", required=True)
    ap.add_argument("--charades-sta"); ap.add_argument("--anet-val2"); ap.add_argument("--qvh-val")
    ap.add_argument("--root", default=os.path.dirname(HERE))
    ap.add_argument("--controls", help="controls table (export_controls.py): also rebuild the ActivityNet protocol swaps")
    a = ap.parse_args()

    sets = build_sets(a)
    for name, s in sets.items():
        b, lab = name.split("-")
        out = os.path.join(a.root, "gpu_kit/data" if lab == "original" else "data/vtg/timelens", f"{name}.json")
        os.makedirs(os.path.dirname(out), exist_ok=True)
        json.dump(s, open(out, "w"))
    keyed = {name: {(v, query_key(q)): (q, x["spans"][i]) for v, x in s.items() for i, q in enumerate(x["queries"])}
             for name, s in sets.items()}

    df = read_table(a.table)
    for c in ("model", "benchmark", "label_set"):
        df[c] = df[c].astype(str)
    os.makedirs(os.path.join(a.root, "results"), exist_ok=True)
    written, skipped, no_label = 0, 0, 0
    for (m, b, lab), g in df.groupby(["model", "benchmark", "label_set"], observed=True, sort=True):
        name = f"{b}-{lab}"
        if name not in keyed:
            no_label += len(g)
            continue
        path = os.path.join(a.root, "results", "aws", "hf", m, f"{name}.jsonl")
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w") as f:
            for r in g.itertuples(index=False):
                if missing(r.raw_answer) and missing(r.pred_start):
                    skipped += 1  # the model gave no answer for this query: not written, as in the original run
                    continue
                hit = keyed[name].get((r.video_id, r.query_key))
                if hit is None:
                    no_label += 1
                    continue
                q, span = hit
                ts = [] if missing(r.pred_start) else [[float(r.pred_start), float(r.pred_end)]]
                ans = None if missing(r.raw_answer) else r.raw_answer
                f.write(json.dumps({f"{r.video_id}.mp4>>>{q}>>>{json.dumps(span)}": {"timestamps": ts, "answers": ans}},
                                   ensure_ascii=False) + "\n")
                written += 1
    if a.controls and "activitynet-original" in keyed:
        import importlib.util
        spec = importlib.util.spec_from_file_location("make_swap_set", os.path.join(a.root, "gpu_kit", "make_swap_set.py"))
        mss = importlib.util.module_from_spec(spec); spec.loader.exec_module(mss); mss.main()
        cd = read_table(a.controls)
        cd = cd[cd["condition"].astype(str) == "protocol-swap"]
        n_swap = 0
        for (m, b), g in cd.groupby([cd["model"].astype(str), cd["benchmark"].astype(str)], sort=True):
            path = os.path.join(a.root, "results", "aws", "hf", m, f"{b}-swap.jsonl")
            os.makedirs(os.path.dirname(path), exist_ok=True)
            with open(path, "w") as f:
                for r in g.itertuples(index=False):
                    hit = keyed[f"{b}-original"].get((r.video_id, r.query_key))
                    if hit is None or (missing(r.pred_start) and r.stop is None):
                        continue
                    q, span = hit
                    ts = [] if missing(r.pred_start) else [[float(r.pred_start), float(r.pred_end)]]
                    f.write(json.dumps({f"{r.video_id}.mp4>>>{q}>>>{json.dumps(span)}": {"timestamps": ts, "answers": None}},
                                       ensure_ascii=False) + "\n")
                    n_swap += 1
        print(f"protocol-swap lines written: {n_swap}")
    print(f"label sets written: {', '.join(sorted(sets))}")
    print(f"prediction lines written: {written}; unanswered queries left out: {skipped}; rows without labels: {no_label}")
    print("next: python make_results.py --no-sync")
    return 0


if __name__ == "__main__":
    sys.exit(main())
