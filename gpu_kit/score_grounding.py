"""Score TimeLens-harness predictions against the paired sets and the blind floors.

Usage: python score_grounding.py <logs_root>
  <logs_root>/<model_tag>_<date>_<time>/<dataset>.jsonl  (TimeLens harness and eval_adapter.py output;
  <dataset>/*.jsonl and <dataset>_<i>.jsonl chunk files are read too)
Per model and dataset: R1@0.3/0.5/0.7, mIoU (best-matching GT window where a
query has several, i.e. NExT-GQA and original QVHighlights), the blind floor
(best fixed window in hindsight, from paired_floors.json), and the share of the
headroom above the floor the model reaches: (mIoU - floor) / (100 - floor). The same metrics on the
blind-proof queries only (data/hard_keys.json from make_hard_keys.py) follow in the "hard" columns.
"""

import glob, json, os, re, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
HARD_PATH = os.path.join(HERE, "data/hard_keys.json")
HARD = {k: {(v, re.sub(r"\s+", " ", q).strip()) for v, q in x} for k, x in json.load(open(HARD_PATH)).items()} \
    if os.path.exists(HARD_PATH) else {}
FLOORS = json.load(open(os.path.join(HERE, "data/paired_floors.json")))
FLOOR_KEY = {"charades-original": "charades-original (same videos)", "activitynet-original": "activitynet-original (same videos)",
             "qvhighlights-original": "qvhighlights-original (same videos)", "charades-timelens": "charades-timelens",
             "activitynet-timelens": "activitynet-timelens", "qvhighlights-timelens": "qvhighlights-timelens",
             "nextgqa-test": "nextgqa-test"}


def windows_index(dataset):
    path = os.path.join(HERE, "data", f"{dataset}.json")
    if not os.path.exists(path):
        return {}
    idx = {}
    for vid, v in json.load(open(path)).items():
        for k, q in enumerate(v["queries"]):
            wins = v.get("all_windows", [[s] for s in v["spans"]])[k]
            q = re.sub(r"\s+", " ", q).strip().strip(".").strip()
            idx[(vid, q)] = wins
    return idx


def iou(p, g):
    inter = max(0.0, min(p[1], g[1]) - max(p[0], g[0]))
    union = max(p[1], g[1]) - min(p[0], g[0])
    return inter / union if union > 0 else 0.0


def norm_q(q):
    return re.sub(r"\s+", " ", q).strip().strip(".").strip()


def score(files, dataset):
    idx = windows_index(dataset)
    hard = {(v, norm_q(q)) for v, q in HARD.get(dataset, ())}
    ious, is_hard, unparsed = [], [], 0
    for f in files:
        for line in open(f):
            line = line.strip()
            if not line:
                continue
            for key, pred in json.loads(line).items():
                video, query, span = key.split(">>>")
                vid = os.path.splitext(video)[0]
                gts = idx.get((vid, norm_q(query))) or [json.loads(span)]
                is_hard.append((vid, norm_q(query)) in hard)
                ts = pred.get("timestamps") or []
                p = ts[0] if ts and ts[0][0] < ts[0][1] else (-100, -100)
                # unparsed: the harness fallback (beyond the video) or a zero-length span, e.g. "0.16s - 0.47s" -> (0, 0)
                unparsed += (p == (-100, -100)) or (p[0] >= float(pred.get("duration") or 1e9))
                ious.append(max(iou(p, g) for g in gts))
    I, H = np.array(ious), np.array(is_hard, bool)
    out = {"n": len(I), "R1@0.3": 100 * np.mean(I >= 0.3), "R1@0.5": 100 * np.mean(I >= 0.5),
           "R1@0.7": 100 * np.mean(I >= 0.7), "mIoU": 100 * I.mean(),
           "unparsed_pct": 100 * unparsed / max(len(I), 1), "hard_n": int(H.sum()), "hard_R1@0.5": 100 * np.mean(I[H] >= 0.5) if H.any() else float("nan"),
           "hard_mIoU": 100 * I[H].mean() if H.any() else float("nan")}
    return out


def runs_and_files(root):
    """{(model, dataset): [jsonl files]} for both output layouts."""
    found = {}
    for run in sorted(glob.glob(os.path.join(root, "*"))):
        if not os.path.isdir(run):
            continue
        model = os.path.basename(run).rsplit("_", 2)[0]
        for f in glob.glob(os.path.join(run, "*.jsonl")) + glob.glob(os.path.join(run, "*", "*.jsonl")):
            rel = os.path.relpath(f, run)
            dataset = rel.split(os.sep)[0] if os.sep in rel else re.sub(r"(_\d+)?\.jsonl$", "", rel)
            found.setdefault((model, dataset), []).append(f)
    for (model, dataset), fs in found.items():  # a merged <dataset>.jsonl replaces its chunk files
        merged = [f for f in fs if os.path.basename(f) == f"{dataset}.jsonl"]
        found[(model, dataset)] = merged or fs
    return found


if __name__ == "__main__":
    root = sys.argv[1]
    print(f"{'model':28s} {'dataset':22s} {'n':>5s} {'R1@0.3':>7s} {'R1@0.5':>7s} {'R1@0.7':>7s} {'mIoU':>6s} {'floor':>6s} "
          f"{'above-floor':>11s} {'hard_n':>6s} {'hR1@0.5':>7s} {'h_mIoU':>6s} {'unparsed%':>9s}")
    rows = []
    for (model, dataset), files in sorted(runs_and_files(root).items()):
        s = score(files, dataset)
        fl = FLOORS.get(FLOOR_KEY.get(dataset, ""), {}).get("best_fixed_window_mIoU", float("nan"))
        above = (s["mIoU"] - fl) / (100 - fl)
        rows.append({"model": model, "dataset": dataset, "floor": fl, "above_floor": above, **s})
        print(f"{model:28s} {dataset:22s} {s['n']:5d} {s['R1@0.3']:7.1f} {s['R1@0.5']:7.1f} {s['R1@0.7']:7.1f} {s['mIoU']:6.1f} "
              f"{fl:6.1f} {above:+11.2f} {s['hard_n']:6d} {s['hard_R1@0.5']:7.1f} {s['hard_mIoU']:6.1f} {s['unparsed_pct']:9.1f}")
    json.dump(rows, open(os.path.join(root, "summary.json"), "w"), indent=1)
