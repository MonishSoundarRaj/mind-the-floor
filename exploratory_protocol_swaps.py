"""EXPLORATORY protocol swaps (declared before scoring in the queue, 2026-12-04; HANDOFF): how much of a model's score,
and of an RL model's gain over its base, comes from the evaluation protocol rather than the weights?

On Charades-STA, original labels (all 3,679 queries), four runs swap protocols:
  Qwen2.5-VL-7B under Time-R1's protocol and under VideoChat-R1's protocol (folders Qwen2.5-VL-7B-Instruct@time-r1,
    @videochat-r1), against Qwen2.5-VL-7B under the TimeLens harness (its pre-registered run);
  Time-R1-7B and VideoChat-R1-7B under the harness protocol for Qwen2.5-VL models (style mimo-vl: the harness prompt
    and settings, answer read after </think>; folders <model>@mimo-vl), against their own protocols (pre-registered).
Reported: mIoU and mean predicted share under each protocol (pre-registered loader), the change from swapping, and each
RL model's gain over the base with both under the same protocol (its own, and the harness), with 95% video-bootstrap
intervals. Usage: python exploratory_protocol_swaps.py [root] [benchmark]   -> results/exploratory_protocol_swaps.json

ActivityNet (added 2026-12-06, user request): `... [root] activitynet` compares the swap runs on a fixed random sample
of 1,001 original-label questions (gpu_kit/make_swap_set.py; dataset "activitynet-swap") with each model's full
own-protocol run restricted to the same questions -> results/exploratory_protocol_swaps_activitynet.json.
"""

import glob, json, os, sys
import numpy as np
from headline_full import ROOT, labels
from prereg_v2_analysis import load

B, SEED = 2000, 0


def largest(root, folder, ds):
    fs = glob.glob(os.path.join(root, "*", folder, f"{ds}.jsonl"))
    return max(fs, key=os.path.getsize) if fs else None


def main():
    root = sys.argv[1] if len(sys.argv) > 1 else os.path.join(ROOT, "results/aws")
    bench = sys.argv[2] if len(sys.argv) > 2 else "charades"
    own_ds = f"{bench}-original"  # the full runs under each model's own protocol
    swap_ds = own_ds if bench == "charades" else f"{bench}-swap"  # the swap runs (ActivityNet: the 1,001-question sample)
    L = labels(os.path.join(ROOT, f"gpu_kit/data/{swap_ds}.json"))
    keys = sorted(L)
    vids = np.array([k[0] for k in keys])
    uv = np.unique(vids)
    rows_of = {v: np.where(vids == v)[0] for v in uv}
    rng = np.random.default_rng(SEED)
    draws = [np.concatenate([rows_of[v] for v in rng.choice(uv, len(uv))]) for _ in range(B)]

    runs = {("Qwen2.5-VL-7B", "harness"): "Qwen2.5-VL-7B-Instruct", ("Qwen2.5-VL-7B", "time-r1"): "Qwen2.5-VL-7B-Instruct@time-r1",
            ("Qwen2.5-VL-7B", "videochat-r1"): "Qwen2.5-VL-7B-Instruct@videochat-r1",
            ("Time-R1-7B", "time-r1"): "Time-R1-7B", ("Time-R1-7B", "harness"): "Time-R1-7B@mimo-vl",
            ("VideoChat-R1-7B", "videochat-r1"): "VideoChat-R1_7B", ("VideoChat-R1-7B", "harness"): "VideoChat-R1_7B@mimo-vl"}
    iou, share, out = {}, {}, {"note": f"EXPLORATORY protocol swaps, {bench} original labels ({len(L)} questions)",
                               "runs": {}}
    for k, folder in runs.items():
        p = largest(root, folder, swap_ds if "@" in folder else own_ds)
        if not p:
            out["runs"][f"{k[0]} | {k[1]}"] = {"missing": folder}
            continue
        r = load(p, L)
        a = np.array([r.get(q, (0.0, 0.0, float("nan"))) for q in keys])
        iou[k], share[k] = a[:, 0], a[:, 2]
        out["runs"][f"{k[0]} | {k[1]}"] = {"folder": folder, "answered": int(sum(q in r for q in keys)), "mIoU": 100 * float(a[:, 0].mean()),
                                           "parse_rate": 100 * float(np.mean(~np.isnan(a[:, 2]))),
                                           "mean_pred_share": float(np.nanmean(a[:, 2]))}

    def diff(x, y):
        d = iou[x] - iou[y]
        bs = [d[i].mean() for i in draws]
        return {"mIoU": 100 * float(d.mean()), "ci95": [100 * float(np.percentile(bs, 2.5)), 100 * float(np.percentile(bs, 97.5))]}

    comp = {}
    for rl, own in (("Time-R1-7B", "time-r1"), ("VideoChat-R1-7B", "videochat-r1")):
        need = [(rl, own), (rl, "harness"), ("Qwen2.5-VL-7B", own), ("Qwen2.5-VL-7B", "harness")]
        if not all(n in iou for n in need):
            continue
        comp[rl] = {"swap_effect_on_rl_model (own - harness)": diff((rl, own), (rl, "harness")),
                    "swap_effect_on_base (rl protocol - harness)": diff(("Qwen2.5-VL-7B", own), ("Qwen2.5-VL-7B", "harness")),
                    "gain_as_published (rl own - base harness)": diff((rl, own), ("Qwen2.5-VL-7B", "harness")),
                    "gain_same_protocol_rl (rl own - base under rl protocol)": diff((rl, own), ("Qwen2.5-VL-7B", own)),
                    "gain_same_protocol_harness (rl harness - base harness)": diff((rl, "harness"), ("Qwen2.5-VL-7B", "harness"))}
    out["comparisons"] = comp
    name = "exploratory_protocol_swaps" + ("" if bench == "charades" else f"_{bench}") + ".json"
    json.dump(out, open(os.path.join(ROOT, "results", name), "w"), indent=1)
    for k, v in out["runs"].items():
        print(f"  {k:32s} " + ("missing " + v["missing"] if "missing" in v else
                                f"mIoU {v['mIoU']:5.1f}  parsed {v['parse_rate']:5.1f}%  share {v['mean_pred_share']:.3f}  n {v['answered']}"))
    for rl, c in comp.items():
        print(rl)
        for name, d in c.items():
            print(f"    {name:58s} {d['mIoU']:+5.1f} [{d['ci95'][0]:+.1f}, {d['ci95'][1]:+.1f}]")


if __name__ == "__main__":
    main()
