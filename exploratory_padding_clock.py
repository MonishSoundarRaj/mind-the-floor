"""EXPLORATORY, POST HOC (devised 2026-12-07 after the padding results were seen; exploratory_padding.py is the analysis
written before the runs and timestamped before it was run): why some models collapse inside black padding.

For each model and padded condition (black, real) on the 300 questions per benchmark: the usable-answer rate; where
the predicted centre falls (inside the target clip or in the padding); mIoU against the true (shifted) labels; and
mIoU if the model's times were measured from the start of the target clip instead of the start of the padded video
(prediction + pre-padding offset). A large rise in the last is consistent with part of the answers being given as times from
the start of the clip. Also records which models receive timestamps interleaved with their frames (Table tab:protocols;
LLaVA-OneVision gets its frames' times as one list in the prompt, so it is not counted). The grouping was chosen after
the results were seen.
Usage: python exploratory_padding_clock.py [root]   -> results/exploratory_padding_clock.json
"""

import glob, json, os, sys
import numpy as np
from headline_full import ROOT, labels

TIMESTAMPS = {"Qwen3-VL-8B-Instruct": True, "TimeLens-8B": True, "TimeLens-7B": True, "InternVL3_5-8B-HF": True,
              "Qwen2.5-VL-7B-Instruct": False, "Time-R1-7B": False, "VideoChat-R1_7B": False,
              "VideoChat-Flash-Qwen2-7B_res448": False, "MiMo-VL-7B-RL": False, "llava-onevision-qwen2-7b-ov-hf": False}


def iou(p, g):
    i = max(0.0, min(p[1], g[1]) - max(p[0], g[0])); u = max(p[1], g[1]) - min(p[0], g[0])
    return i / u if u > 0 else 0.0


def main():
    root = sys.argv[1] if len(sys.argv) > 1 else os.path.join(ROOT, "results/aws")
    out = {"note": "EXPLORATORY, post hoc: padding failure modes", "per_frame_timestamps": TIMESTAMPS}
    for b in ("charades", "activitynet"):
        plan = json.load(open(os.path.join(ROOT, f"results/padding_plan_{b}.json")))
        out[b] = {}
        for c in ("padblack", "padreal"):
            L = labels(os.path.join(ROOT, f"gpu_kit/data/{b}-{c}.json"))
            out[b][c] = {}
            for m in TIMESTAMPS:
                fs = glob.glob(os.path.join(root, "*", m, f"{b}-{c}.jsonl"))
                if not fs:
                    continue
                pred = {}
                for line in open(max(fs, key=os.path.getsize)):
                    for k, v in json.loads(line).items():
                        pred[os.path.splitext(k.split(">>>")[0])[0]] = (v.get("timestamps") or [None])[0]
                ok = clip = 0; sh, un = [], []
                for (vid, q), x in L.items():
                    base = vid.rsplit("__", 1)[0]
                    a, T, D = plan[base]["a"], plan[base]["target_dur"], x["d"]
                    s = pred.get(vid)
                    if not (s is not None and len(s) == 2 and s[0] < s[1] and s[0] < D):
                        sh.append(0.0); un.append(0.0); continue
                    ok += 1; clip += a <= (s[0] + s[1]) / 2 <= a + T
                    sh.append(max(iou(s, w) for w in x["wins"]))
                    un.append(max(iou((s[0] + a, s[1] + a), w) for w in x["wins"]))
                n = len(L)
                out[b][c][m] = {"n": n, "usable_pct": 100 * ok / n, "centre_in_clip_pct": 100 * clip / n,
                                "centre_in_padding_pct": 100 * (ok - clip) / n, "mIoU": 100 * float(np.mean(sh)),
                                "mIoU_if_times_from_clip_start": 100 * float(np.mean(un))}
    # real distractors: each model's score minus returning exactly the inserted clip (a clip oracle), with a 95%
    # bootstrap interval over questions (2,000 draws, seed 0)
    sys.path.insert(0, ROOT)
    from prereg_v2_analysis import load
    rng = np.random.default_rng(0)
    out["minus_clip_oracle_real"] = {}
    for b in ("charades", "activitynet"):
        plan = json.load(open(os.path.join(ROOT, f"results/padding_plan_{b}.json")))
        L = labels(os.path.join(ROOT, f"gpu_kit/data/{b}-padreal.json"))
        oracle = {k: max(iou((plan[k[0].rsplit("__", 1)[0]]["a"], plan[k[0].rsplit("__", 1)[0]]["a"]
                                + plan[k[0].rsplit("__", 1)[0]]["target_dur"]), w) for w in x["wins"]) for k, x in L.items()}
        out["minus_clip_oracle_real"][b] = {}
        for m in TIMESTAMPS:
            fs = glob.glob(os.path.join(root, "*", m, f"{b}-padreal.jsonl"))
            if not fs:
                continue
            r = load(max(fs, key=os.path.getsize), L)
            d = np.array([r.get(k, (0.0,))[0] - oracle[k] for k in L])
            bs = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(2000)]
            out["minus_clip_oracle_real"][b][m] = {"mIoU": 100 * float(d.mean()),
                                                   "ci95": [100 * float(np.percentile(bs, 2.5)), 100 * float(np.percentile(bs, 97.5))]}
    json.dump(out, open(os.path.join(ROOT, "results/exploratory_padding_clock.json"), "w"), indent=1)
    for b in ("charades", "activitynet"):
        for c in ("padblack", "padreal"):
            print(f"{b} {c}")
            for m, r in out[b][c].items():
                print(f"  {m[:26]:26s} ts={'y' if TIMESTAMPS[m] else 'n'} usable {r['usable_pct']:5.1f} in-clip {r['centre_in_clip_pct']:5.1f}"
                      f" mIoU {r['mIoU']:5.1f} shifted {r['mIoU_if_times_from_clip_start']:5.1f}")


if __name__ == "__main__":
    main()
