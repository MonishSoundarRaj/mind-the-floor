"""EXPLORATORY blind-video control (requested by the user 2026-12-06, after the ActivityNet result; written before any
blind run finished; HANDOFF 16g). Do the models use the video?

On 300 original-label questions per benchmark (gpu_kit/make_blind_sets.py: at most one per video, seed 0) each model
answers three times: with the real frames (its existing original-label run), with every frame black, and with the
frames shuffled in time (same count, size, timestamps and prompt; eval_adapter.py / patch_timelens.py). Scored with
the pre-registered loader (prereg_v2_analysis.load: first span, unparsed = 0) against the original labels.
Reported per model and benchmark: mIoU, cIoU, parse rate and mean predicted share under each condition; the drop
real - black and real - shuffled with a 95% bootstrap interval over questions (one question per video, so this is
also a video bootstrap); and how far the answers move (mean IoU between a model's blind and real answer to the same
question). Reference: predicting the whole video for every question (the content-free floor) on the same questions.
All ten pre-registered models are reported; those the pre-registered rule excludes on a benchmark are flagged.
Usage: python exploratory_blind_control.py [root]   -> results/exploratory_blind_control.json
"""

import glob, json, os, sys
import numpy as np
from headline_full import ROOT, labels, nq
from exploratory_labels import files_for, excluded_models
from prereg_v2_analysis import PREREG_MODELS, load

CONDS = ("black", "shuffled")
B, SEED = 1000, 0


def iou(p, g):
    i = max(0.0, min(p[1], g[1]) - max(p[0], g[0])); u = max(p[1], g[1]) - min(p[0], g[0])
    return i / u if u > 0 else 0.0


def spans(path, keys):
    """{key: first predicted span or None}, the loader's parse rule, for answer-movement only."""
    out = {}
    for line in open(path):
        for k, v in json.loads(line).items():
            vid, q, _ = k.split(">>>")
            out[(os.path.splitext(vid)[0], nq(q))] = v.get("timestamps") or []
    return out


def largest(root, model, ds):
    fs = glob.glob(os.path.join(root, "*", model, f"{ds}.jsonl"))
    return max(fs, key=os.path.getsize) if fs else None


def main():
    root = sys.argv[1] if len(sys.argv) > 1 else os.path.join(ROOT, "results/aws")
    rng = np.random.default_rng(SEED)
    out = {"note": "EXPLORATORY blind-video control (user request 2026-12-06, after the ActivityNet result)"}
    for b in ("charades", "activitynet"):
        LO = labels(os.path.join(ROOT, f"gpu_kit/data/{b}-original.json"))
        sub = labels(os.path.join(ROOT, f"gpu_kit/data/{b}-blind.json"))
        keys = sorted(sub)
        assert all(k in LO for k in keys)
        L = {k: LO[k] for k in keys}
        floor = 100 * np.mean([max(iou((0.0, L[k]["d"]), w) for w in L[k]["wins"]) for k in keys])
        F = files_for(b, root, include_excluded=True)
        bad = excluded_models(b, F)
        res = {"n": len(keys), "whole_video_floor_mIoU": floor, "models": {}}
        for m in sorted(PREREG_MODELS):
            f = {"real": F.get((m, "original"))}
            f.update({c: largest(root, m, f"{b}-blind-{c}") for c in CONDS})
            if not f["real"]:
                continue
            per = {c: load(p, L) for c, p in f.items() if p}
            arr = {c: np.array([per[c].get(k, (0.0, 0.0, float("nan"))) for k in keys]) for c in per}
            row = {"excluded_by_prereg_rule": m in bad}
            for c, a in arr.items():
                n_ans = sum(k in per[c] for k in keys)
                sh = a[:, 2]
                row[c] = {"answered": n_ans, "parse_rate": 100 * float(np.mean(~np.isnan(sh))),
                          "mIoU": 100 * float(a[:, 0].mean()), "cIoU": 100 * float(a[:, 1].mean()),
                          "mean_pred_share": float(np.nanmean(sh)) if np.any(~np.isnan(sh)) else None}
            for c in CONDS:
                if c not in arr or row[c]["answered"] < len(keys):
                    continue  # report drops only for complete runs
                d = arr["real"][:, 0] - arr[c][:, 0]
                boots = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(B)]
                row[f"drop_{c}"] = {"mIoU": 100 * float(d.mean()),
                                    "ci95": [100 * float(np.percentile(boots, 2.5)), 100 * float(np.percentile(boots, 97.5))]}
                sr, sc = spans(f["real"], keys), spans(f[c], keys)
                mv = [iou(sr[k][0], sc[k][0]) for k in keys if sr.get(k) and sc.get(k)]
                row[f"answer_overlap_real_vs_{c}"] = float(np.mean(mv)) if mv else None
            res["models"][m] = row
        out[b] = res
    path = os.path.join(ROOT, "results/exploratory_blind_control.json")
    json.dump(out, open(path, "w"), indent=1)
    for b in ("charades", "activitynet"):
        r = out[b]
        print(f"{b}: {r['n']} questions; whole-video floor {r['whole_video_floor_mIoU']:.1f} mIoU")
        for m, row in r["models"].items():
            cells = "  ".join(f"{c} {row[c]['mIoU']:5.1f} ({row[c]['answered']})" for c in ("real",) + CONDS if c in row)
            flag = "  [excluded by the pre-registered rule]" if row["excluded_by_prereg_rule"] else ""
            print(f"  {m:34s} {cells}{flag}")


if __name__ == "__main__":
    main()
