#!/usr/bin/env python3
"""Build the public prediction table and the summary tables for the Mind the Floor release.

What it does
  1. Finds every finished prediction file <runs>/**/<model>/<dataset>.jsonl, where <dataset> is one of
     {charades, activitynet, qvhighlights} x {original, timelens}. Progress files (<dataset>_0.jsonl) and smoke tests
     (<dataset>@N.jsonl) are skipped. When the same model and dataset appear more than once, the largest file is kept
     (a failed attempt can leave an empty or short copy).
  2. Scores every query of the label set with the paper's definitions (see "Scoring" below) and writes one tidy table,
     predictions/predictions.parquet (or predictions.jsonl.gz when pandas or pyarrow is missing).
  3. Writes summary.json and summary.md (per model x benchmark x label set, plus the whole-video floor) and copies
     summary.json into space/ for the leaderboard page.

Scoring (the same as the paper's analysis code)
  - A prediction is the first [start, end] pair the model's parser returned.
  - It is unparsed, and scores 0, if it is missing, has zero or negative length, or starts at or after the end of the
    video. (The harness writes [D+10, D+20] when it finds no answer.)
  - IoU: temporal intersection over union with the ground truth. When a query has several ground-truth windows
    (QVHighlights original labels), the best window is used.
  - cIoU (length-free): a window of the ground-truth length is placed at the predicted centre, clipped to the video,
    and scored by IoU. It keeps where the model looked and ignores how long it said the moment lasts.
  - Means are over every query in the label set; queries with no prediction count as unparsed.
  - Mean predicted share: mean of (end - start) / duration over parsed predictions.
  - Whole-video floor: predict [0, duration] for every query, without looking at the video.

Ground truth is not written to the table (see DATASHEET.md for the licence reasons). join_labels.py adds it back from
the official annotation files.

Usage (from the project root; rerun as more runs finish, it overwrites its outputs):
  .venv/bin/python release/export_predictions.py
  python3 release/export_predictions.py --runs results/aws --format jsonl
Options: by default the query column is left empty (Charades' terms forbid redistributing its annotations) and
query_key joins with the official files; --with-query-text fills it; --crosscheck compares every per-query
score with the project's own analysis code when that code is importable.
"""

import argparse, datetime, glob, gzip, hashlib, json, math, os, re, shutil, sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)

BENCHMARKS = ("charades", "activitynet", "qvhighlights")
LABEL_SETS = ("original", "timelens")
DATASETS = {f"{b}-{s}": (b, s) for b in BENCHMARKS for s in LABEL_SETS}
THRESHOLDS = (0.3, 0.5, 0.7)

# Numbers the export must reproduce (paper tables; TimeLens-8B also matches TimeLens Table 1, 55.2).
EXPECTED_MIOU = {("TimeLens-8B", "charades", "timelens"): 55.4,
                 ("Qwen2.5-VL-7B-Instruct", "charades", "original"): 54.7,
                 ("MiMo-VL-7B-RL", "charades", "timelens"): 38.5}

# One line per protocol ("style"). The full settings are in the evaluation code released with the paper.
STYLES = {
    "harness": "TimeLens evaluation harness: TimeLens grounding prompt, 2 fps, 64 to 14,336 visual tokens, greedy, "
               "TimeLens answer parser.",
    "mimo-vl": "TimeLens harness settings for Qwen2.5-VL models (prompt, 2 fps, token budget), greedy; the answer is "
               "read after </think> with the TimeLens parser.",
    "time-r1": "Time-R1's own prompt and settings, greedy; the answer 'a to b' is read inside <answer>.",
    "videochat-r1": "VideoChat-R1's own thinking prompt and settings (3,584 x 28 x 28 pixel budget), greedy; the "
                    "answer is read inside <answer>.",
    "internvl": "TimeLens's GPT-4o protocol: 1 fps frames, each labelled 'Frame at t s:', at most 64 frames, one "
                "448 px tile per frame, TimeLens prompt and parser, greedy.",
    "videochat-flash": "VideoChat-Flash's own chat API, its grounding prompt and parser, 512 frames, greedy.",
    "llava-ov": "32 uniform frames with the LLaVA-Video time instruction, TimeLens prompt and parser, greedy.",
    "qwen-native": "The harness's Qwen3-VL video settings (2 fps, 64 to 14,336 visual tokens, timestamps) served with "
                   "vLLM, TimeLens prompt and parser, greedy, thinking off.",
    "frames": "TimeLens's GPT-4o protocol (1 fps, at most 64 labelled frames) served with vLLM, TimeLens prompt and "
              "parser, greedy, thinking off.",
    "molmo-native": "Molmo3's own video loader (up to 2 fps, at most 128 frames), TimeLens prompt and parser, greedy, "
                    "thinking off.",
}

# Output folder -> (Hugging Face id, family, style, pre-registered). The first ten are the frozen pre-registered pool
# (paper/PREREGISTRATION_v2.md); the rest are the exploratory extension.
MODELS = {
    "Qwen2.5-VL-7B-Instruct": ("Qwen/Qwen2.5-VL-7B-Instruct", "Qwen2.5-VL", "harness", True),
    "Time-R1-7B": ("Boshenxx/Time-R1-7B", "Qwen2.5-VL", "time-r1", True),
    "VideoChat-R1_7B": ("OpenGVLab/VideoChat-R1_7B", "Qwen2.5-VL", "videochat-r1", True),
    "MiMo-VL-7B-RL": ("XiaomiMiMo/MiMo-VL-7B-RL", "Qwen2.5-VL", "mimo-vl", True),
    "TimeLens-7B": ("TencentARC/TimeLens-7B", "Qwen2.5-VL", "harness", True),
    "Qwen3-VL-8B-Instruct": ("Qwen/Qwen3-VL-8B-Instruct", "Qwen3-VL", "harness", True),
    "TimeLens-8B": ("TencentARC/TimeLens-8B", "Qwen3-VL", "harness", True),
    "VideoChat-Flash-Qwen2-7B_res448": ("OpenGVLab/VideoChat-Flash-Qwen2-7B_res448", "UMT + Qwen2", "videochat-flash",
                                        True),
    "InternVL3_5-8B-HF": ("OpenGVLab/InternVL3_5-8B-HF", "InternViT + Qwen3", "internvl", True),
    "llava-onevision-qwen2-7b-ov-hf": ("llava-hf/llava-onevision-qwen2-7b-ov-hf", "SigLIP + Qwen2", "llava-ov", True),
    "Qwen3.5-9B": ("Qwen/Qwen3.5-9B", "Qwen3.5", "qwen-native", False),
    "Qwen3.6-27B": ("Qwen/Qwen3.6-27B", "Qwen3.6", "qwen-native", False),
    "Qwen3.6-27B-FP8": ("Qwen/Qwen3.6-27B-FP8", "Qwen3.6", "qwen-native", False),
    "Qwen3.8-27B": ("Qwen/Qwen3.8-27B", "Qwen3.8", "qwen-native", False),
    "Qwen3.8-27B-FP8": ("Qwen/Qwen3.8-27B-FP8", "Qwen3.8", "qwen-native", False),
    "gemma-4-12B-it": ("google/gemma-4-12B-it", "Gemma 4", "frames", False),
    "Molmo3-8B": ("allenai/Molmo3-8B", "Molmo3", "molmo-native", False),
}
FLOOR_NAME = "Whole video (content-free floor)"

nq = lambda q: re.sub(r"\s+", " ", q).strip().strip(".").strip()  # query normalisation used for matching


def query_key(q):
    """Stable join key for a query: first 16 hex digits of SHA-1 of the normalised query text."""
    return hashlib.sha1(nq(q).encode("utf-8")).hexdigest()[:16]


def iou(p, g):
    i = max(0.0, min(p[1], g[1]) - max(p[0], g[0])); u = max(p[1], g[1]) - min(p[0], g[0])
    return i / u if u > 0 else 0.0


def ciou(p, g, d):
    c, L = (p[0] + p[1]) / 2, g[1] - g[0]
    return iou((max(0.0, c - L / 2), min(d, c + L / 2)), g)


def load_labels(path):
    """{(video_id, normalised query): {"q": query text, "wins": [(s, e), ...], "d": duration}}, in file order."""
    out = {}
    for v, x in json.load(open(path)).items():
        wins = x.get("all_windows") or [[s] for s in x["spans"]]
        for q, w in zip(x["queries"], wins):
            out[(v, nq(q))] = {"q": q.strip(), "wins": [tuple(map(float, s)) for s in w], "d": float(x["duration"])}
    return out


def label_path(args, bench, lset):
    return os.path.join(args.labels_original, f"{bench}-original.json") if lset == "original" \
        else os.path.join(args.labels_timelens, f"{bench}-timelens.json")


def parse_jobs(paths):
    """Output folder -> (Hugging Face id, style) from job lists ("kind:style:org/model dataset"); a fallback for
    models missing from MODELS."""
    found = {}
    for p in paths:
        if not os.path.exists(p):
            continue
        for line in open(p):
            line = line.split("#")[0].strip()
            if not line or line.count(":") < 2:
                continue
            kind, style, rest = line.split(":", 2)
            hf = rest.split()[0]
            tag = hf.split("/")[-1]
            if kind == "proto":
                tag = f"{tag}@{style}"
            elif kind == "new" and style.endswith("-check"):
                tag, style = f"{tag}@vllm", style[: -len("-check")]
            found.setdefault(tag, (hf, "harness" if style == "-" else style))
    return found


def model_info(folder, jobs):
    """(hf id, family, style, protocol text, pre-registered, note) for an output folder."""
    base, _, suffix = folder.partition("@")
    if folder in MODELS:
        hf, fam, style, pre = MODELS[folder]
        note = "" if pre else "exploratory: model outside the pre-registered pool"
    elif suffix and base in MODELS:
        hf, fam, _, _ = MODELS[base]
        style = "qwen-native" if suffix == "vllm" else suffix
        pre = False
        note = ("exploratory: engine check, the same model through the vLLM path used for the 2026 models"
                if suffix == "vllm" else f"exploratory: protocol check, {base} run under the {suffix} protocol")
    else:
        hf, style = jobs.get(folder, (None, "unknown"))
        fam, pre = (hf.split("/")[0] if hf else "unknown"), False
        note = "exploratory: model not in the release registry; check its metadata"
        print(f"WARNING: {folder} is not in MODELS; add it with its family and style", file=sys.stderr)
    return hf, fam, style, f"{style}: {STYLES.get(style, 'see the evaluation code')}", pre, note


def find_runs(runs):
    """{(model folder, dataset): largest file}. Paths are used only to read; they are never written out."""
    best = {}
    for path in glob.glob(os.path.join(runs, "**", "*.jsonl"), recursive=True):
        ds = os.path.basename(path)[: -len(".jsonl")]
        if ds not in DATASETS:  # skips <dataset>_0.jsonl progress files and <dataset>@N.jsonl smoke tests
            continue
        key = (os.path.basename(os.path.dirname(path)), ds)
        if key not in best or os.path.getsize(path) > os.path.getsize(best[key]):
            best[key] = path
    return best


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def score_file(path, L):
    """Per-query rows for every key of label set L, plus counts. Mirrors the analysis loader: last line wins for a
    repeated key, keys not in L are ignored."""
    preds, n_lines, unmatched = {}, 0, 0
    with open(path) as f:
        for line in f:
            if not line.strip():
                continue
            n_lines += 1
            for key, v in json.loads(line).items():
                vid, q, _ = key.split(">>>")  # the third field is the ground-truth span; it is dropped here
                k = (os.path.splitext(vid)[0], nq(q))
                if k in L:
                    preds[k] = v
                else:
                    unmatched += 1
    rows = []
    for k, lab in L.items():
        d, W = lab["d"], lab["wins"]
        v = preds.get(k)
        ts = (v.get("timestamps") or []) if v else []
        first = None
        if ts:
            try:
                first = (float(ts[0][0]), float(ts[0][1]))
            except (TypeError, ValueError, IndexError):
                first = None
        p = first if first and first[0] < first[1] and first[0] < d else None
        rows.append({"video_id": k[0], "query": lab["q"], "query_key": query_key(lab["q"]), "duration": d,
                     "raw_answer": None if v is None else v.get("answers"),
                     "pred_start": first[0] if first else None, "pred_end": first[1] if first else None,
                     "parsed": p is not None,
                     "iou": max(iou(p, w) for w in W) if p else 0.0,
                     "ciou": max(ciou(p, w, d) for w in W) if p else 0.0,
                     "_share": (p[1] - p[0]) / d if p else None})
    return rows, {"lines": n_lines, "matched": len(preds), "unmatched_keys": unmatched}


def summarise(rows, n):
    """Summary metrics in percent (share as a fraction of the video, 0 to 1)."""
    parsed = [r for r in rows if r["parsed"]]
    shares = [r["_share"] for r in parsed]
    out = {"n": n, "n_parsed": len(parsed), "parse_rate": 100 * len(parsed) / n,
           "miou": 100 * sum(r["iou"] for r in rows) / n}
    for t in THRESHOLDS:
        out[f"r@{t}"] = 100 * sum(r["iou"] >= t for r in rows) / n
    out["ciou"] = 100 * sum(r["ciou"] for r in rows) / n
    out["mean_pred_share"] = sum(shares) / len(shares) if shares else None
    return out


def floor_row(L):
    """Whole-video prediction [0, d] for every query."""
    rows = [{"iou": max(iou((0.0, x["d"]), w) for w in x["wins"]),
             "ciou": max(ciou((0.0, x["d"]), w, x["d"]) for w in x["wins"]),
             "parsed": True, "_share": 1.0} for x in L.values()]
    return summarise(rows, len(L))


def rnd(x, k=4):
    return None if x is None or (isinstance(x, float) and math.isnan(x)) else round(x, k)


def crosscheck(path, L, rows):
    """Compare per-query scores with prereg_v2_analysis.load from the project, if importable."""
    sys.path.insert(0, ROOT)
    try:
        from prereg_v2_analysis import load
    except Exception as e:  # not available outside the project repository
        return f"skipped ({type(e).__name__})"
    ref = load(path, {k: {"wins": v["wins"], "d": v["d"]} for k, v in L.items()})
    bad = 0
    for k, r in zip(L, rows):
        a, b, s = ref.get(k, (0.0, 0.0, float("nan")))
        s2 = r["_share"] if r["_share"] is not None else float("nan")
        if abs(a - r["iou"]) > 1e-9 or abs(b - r["ciou"]) > 1e-9 or not (s == s2 or (s != s and s2 != s2)):
            bad += 1
    return "ok" if bad == 0 else f"{bad} mismatches"


def write_table(records, out_dir, fmt):
    cols = ["model", "hf_model_id", "family", "protocol", "pre_registered", "benchmark", "label_set", "video_id",
            "query", "query_key", "duration", "raw_answer", "pred_start", "pred_end", "parsed", "iou", "ciou"]
    for old in glob.glob(os.path.join(out_dir, "predictions.*")):
        os.remove(old)
    if fmt in ("auto", "parquet"):
        try:
            import pandas as pd
            import pyarrow  # noqa: F401
            df = pd.DataFrame.from_records(records, columns=cols)
            for c in ("model", "hf_model_id", "family", "protocol", "benchmark", "label_set"):
                df[c] = df[c].astype("category")
            path = os.path.join(out_dir, "predictions.parquet")
            df.to_parquet(path, index=False, compression="zstd")
            return path
        except ImportError:
            if fmt == "parquet":
                raise
    path = os.path.join(out_dir, "predictions.jsonl.gz")
    with gzip.open(path, "wt", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps({c: r[c] for c in cols}, ensure_ascii=False) + "\n")
    return path


def fmt(x, k=1):
    return "" if x is None else f"{x:.{k}f}"


def write_markdown(summary, path):
    L = ["# Mind the Floor: summary tables", "",
         f"Generated {summary['generated_utc']} by `export_predictions.py`. "
         f"{summary['status_note']}", "",
         "All scores are in percent except the mean predicted share, which is a fraction of the video (0 to 1). "
         "Means are over every query in the label set; a missing or unparsed answer scores 0. "
         "Rows marked *exploratory* are outside the pre-registered pool of ten models. "
         "The floor row predicts the whole video for every query, without looking at it. "
         "It is scored exactly like the models: ground truth is not clipped to the video, and when a query has "
         "several windows the best one counts. "
         "Floor-norm. is (mIoU - floor) / (100 - floor), so 0 means the floor and 100 means perfect.", ""]
    rc = summary["reproduction_check"]
    L += ["## Reproduction check", "", "| Model | Set | Expected mIoU | Recomputed | Result |", "|---|---|---|---|---|"]
    for c in rc:
        L.append(f"| {c['model']} | {c['benchmark']}-{c['label_set']} | {c['expected']:.1f} | "
                 f"{fmt(c['recomputed'])} | {c['result']} |")
    L.append("")
    for b in BENCHMARKS:
        for s in LABEL_SETS:
            rows = [r for r in summary["rows"] if r["benchmark"] == b and r["label_set"] == s]
            models = [r for r in rows if r["kind"] != "floor"]
            if not models:
                L += [f"## {b} ({s} labels)", "", "No finished runs yet.", ""]
                continue
            fl = next(r for r in rows if r["kind"] == "floor")
            L += [f"## {b} ({s} labels), {fl['n']} queries", "",
                  "| Model | Type | Parsed % | mIoU | Floor-norm. | R@0.3 | R@0.5 | R@0.7 | cIoU | Share | Status |",
                  "|---|---|---|---|---|---|---|---|---|---|---|"]
            for r in sorted(rows, key=lambda r: -r["miou"]):
                typ = "floor" if r["kind"] == "floor" else ("pre-registered" if r["pre_registered"] else "exploratory")
                name = f"**{r['model']}**" if r["kind"] == "floor" else r["model"]
                L.append(f"| {name} | {typ} | {fmt(r['parse_rate'])} | {fmt(r['miou'])} | "
                         f"{fmt(r['miou_floor_norm'])} | {fmt(r['r@0.3'])} | {fmt(r['r@0.5'])} | {fmt(r['r@0.7'])} | "
                         f"{fmt(r['ciou'])} | {fmt(r['mean_pred_share'], 3)} | {r['status']} |")
            L.append("")
    open(path, "w").write("\n".join(L))


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--runs", default=os.path.join(ROOT, "results/aws"), help="folder searched for <model>/<dataset>.jsonl")
    ap.add_argument("--labels-original", default=os.path.join(ROOT, "gpu_kit/data"))
    ap.add_argument("--labels-timelens", default=os.path.join(ROOT, "data/vtg/timelens"))
    ap.add_argument("--jobs", nargs="*", default=[os.path.join(ROOT, "gpu_kit/aws/jobs_v2.txt"),
                                                 os.path.join(ROOT, "gpu_kit/aws/jobs_big.txt")])
    ap.add_argument("--out", default=HERE)
    ap.add_argument("--format", choices=("auto", "parquet", "jsonl"), default="auto")
    ap.add_argument("--with-query-text", action="store_true",
                    help="fill the query column (off by default: Charades' terms forbid redistributing its annotations)")
    ap.add_argument("--crosscheck", action="store_true")
    a = ap.parse_args()

    jobs = parse_jobs(a.jobs)
    labels = {ds: load_labels(label_path(a, b, s)) for ds, (b, s) in DATASETS.items()}
    vq = {}  # (benchmark, video) -> every query text of that video in either label set, longest first, for masking
    for ds, (b, s) in DATASETS.items():
        for (v, qn) in labels[ds]:
            vq.setdefault(b, {}).setdefault(v, set()).add(qn)
    vq = {b: {v: [re.compile(r"\s+".join(map(re.escape, q.split())), re.IGNORECASE)
                  for q in sorted(qs, key=len, reverse=True) if len(q) > 3] for v, qs in d.items()} for b, d in vq.items()}
    runs = find_runs(a.runs)
    records, srows, manifest = [], [], []
    for (folder, ds), path in sorted(runs.items()):
        b, s = DATASETS[ds]
        hf, fam, style, proto, pre, note = model_info(folder, jobs)
        rows, counts = score_file(path, labels[ds])
        sm = summarise(rows, len(labels[ds]))
        status = "complete" if counts["matched"] == len(labels[ds]) else f"partial ({counts['matched']} of {len(labels[ds])})"
        if a.crosscheck:
            print(f"crosscheck {folder} {ds}: {crosscheck(path, labels[ds], rows)}")
        srows.append({"kind": "model", "model": folder, "hf_model_id": hf, "family": fam, "style": style,
                      "protocol": proto, "pre_registered": pre, "exploratory": not pre, "note": note,
                      "benchmark": b, "label_set": s, "status": status, "n_predicted": counts["matched"],
                      "below_95pct_parsed": sm["parse_rate"] < 95, **sm})
        manifest.append({"model": folder, "dataset": ds, "source_sha256": sha256(path), **counts,
                         "rows": len(rows)})
        for r in rows:
            r.pop("_share")
            if not a.with_query_text:  # query text is annotation text (Charades, QVHighlights terms): leave it out,
                if isinstance(r["raw_answer"], str):  # also where a model's answer repeats any query of the video
                    for pat in vq.get(b, {}).get(r["video_id"], ()):
                        r["raw_answer"] = pat.sub("<query>", r["raw_answer"])
                r["query"] = None
            records.append({"model": folder, "hf_model_id": hf, "family": fam, "protocol": proto,
                            "pre_registered": pre, "benchmark": b, "label_set": s, **r})
    floors = {}
    for ds, (b, s) in DATASETS.items():
        fl = floor_row(labels[ds])
        floors[ds] = fl["miou"]
        srows.append({"kind": "floor", "model": FLOOR_NAME, "hf_model_id": None, "family": None, "style": None,
                      "protocol": "Predict [0, duration] for every query; no video, no query text.",
                      "pre_registered": None, "exploratory": False, "note": "reference row", "benchmark": b,
                      "label_set": s, "status": "complete", "n_predicted": fl["n"], "below_95pct_parsed": False, **fl})
    for r in srows:
        f = floors[f"{r['benchmark']}-{r['label_set']}"]
        r["floor_miou"] = f
        r["miou_floor_norm"] = 100 * (r["miou"] - f) / (100 - f)
        for k in ("parse_rate", "miou", "r@0.3", "r@0.5", "r@0.7", "ciou", "floor_miou", "miou_floor_norm"):
            r[k] = rnd(r[k])
        r["mean_pred_share"] = rnd(r["mean_pred_share"], 6)

    checks = []
    for (m, b, s), exp in EXPECTED_MIOU.items():
        got = next((r["miou"] for r in srows if (r["model"], r["benchmark"], r["label_set"]) == (m, b, s)), None)
        checks.append({"model": m, "benchmark": b, "label_set": s, "expected": exp, "recomputed": got,
                       "result": "missing" if got is None else ("pass" if round(got, 1) == exp else "FAIL")})

    os.makedirs(os.path.join(a.out, "predictions"), exist_ok=True)
    table = write_table(records, os.path.join(a.out, "predictions"), a.format)
    n_models = len({r["model"] for r in srows if r["kind"] == "model"})
    n_cells = sum(r["kind"] == "model" for r in srows)
    partial = sum(r["kind"] == "model" and r["status"] != "complete" for r in srows)
    summary = {
        "title": "Mind the Floor: per-query predictions of video LLMs on temporal grounding benchmarks",
        "generated_utc": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
        "status_note": (f"{n_cells} model x benchmark x label-set results from {n_models} model folders "
                        f"({partial} partial). Runs still in progress are missing, so the tables are partial."),
        "definitions": {
            "n": "queries in the label set",
            "parse_rate": "percent of queries with a usable answer: a [start, end] pair with end > start and start "
                          "before the video end; anything else scores 0",
            "miou": "mean temporal IoU with the ground truth x 100 (best window when there are several)",
            "r@k": "percent of queries with IoU >= k",
            "ciou": "length-free score x 100: a window of the ground-truth length at the predicted centre, clipped "
                    "to the video, scored by IoU",
            "mean_pred_share": "mean of (end - start) / duration over parsed answers (0 to 1)",
            "floor_miou": "mIoU of predicting the whole video for every query, scored like the models (ground truth "
                          "not clipped; best window when there are several)",
            "miou_floor_norm": "(mIoU - floor) / (100 - floor) x 100: 0 at the floor, 100 for perfect answers",
            "status": "complete when every query has a prediction line; partial runs are still in progress or failed",
            "below_95pct_parsed": "true when under 95% of answers parse (the pre-registered exclusion rule for a "
                                  "failed run)",
        },
        "label_sets": {"original": "the benchmark's original annotations on the TimeLens-Bench videos",
                       "timelens": "TimeLens-Bench re-annotation (Zhang et al., CVPR 2026) of the same videos"},
        "reproduction_check": checks,
        "rows": srows,
    }
    json.dump(summary, open(os.path.join(a.out, "summary.json"), "w"), indent=1)
    json.dump({"generated_utc": summary["generated_utc"], "table": os.path.basename(table), "rows": len(records),
               "query_text_included": a.with_query_text, "ground_truth_included": False, "files": manifest},
              open(os.path.join(a.out, "predictions", "manifest.json"), "w"), indent=1)
    write_markdown(summary, os.path.join(a.out, "summary.md"))
    os.makedirs(os.path.join(a.out, "space"), exist_ok=True)
    shutil.copy(os.path.join(a.out, "summary.json"), os.path.join(a.out, "space", "summary.json"))

    print(f"table: {os.path.relpath(table, a.out)} ({len(records)} rows)")
    print(summary["status_note"])
    for (b, s) in DATASETS.values():
        cell = [r for r in srows if r["benchmark"] == b and r["label_set"] == s and r["kind"] == "model"]
        print(f"  {b}-{s}: {len(cell)} models ({sum(r['pre_registered'] for r in cell)} pre-registered), "
              f"floor mIoU {floors[f'{b}-{s}']:.1f}")
    for c in checks:
        print(f"reproduction {c['model']} {c['benchmark']}-{c['label_set']}: expected {c['expected']}, "
              f"got {c['recomputed']} -> {c['result']}")
    return 0 if all(c["result"] != "FAIL" for c in checks) else 1


if __name__ == "__main__":
    sys.exit(main())
