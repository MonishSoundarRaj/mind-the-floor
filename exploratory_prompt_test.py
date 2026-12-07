"""EXPLORATORY (not pre-registered; stated in HANDOFF section 16d before any output): is a model's moment-length habit
promptable? Time-R1 and TimeLens-8B on the 870 Charades questions whose text is identical in both label sets, under
their default prompt (the existing original-label Charades run, restricted to these questions) and with one extra
sentence asking for the tightest interval ("tight") or the full interval with preparation and aftermath ("full").
For each model and prompt: parse rate, median predicted length (s), and mIoU under the original (O) and TimeLens (C)
labels on the same 870 questions. Same loader and parse rule as prereg_v2_analysis.py.
Usage: .venv/bin/python exploratory_prompt_test.py [results root] -> results/exploratory_prompt_test.json
"""

import glob, json, os, sys
import numpy as np
from headline_full import ROOT, labels
from prereg_v2_analysis import load

MODELS = ("Time-R1-7B", "TimeLens-8B")
PROMPTS = {"default": "charades-original", "tight": "charades-identical-tight", "full": "charades-identical-full"}


def largest(root, model, ds):
    f = glob.glob(os.path.join(root, "*", model, f"{ds}.jsonl"))
    return max(f, key=os.path.getsize) if f else None


def main(root=os.path.join(ROOT, "results/aws")):
    O = labels(os.path.join(ROOT, "gpu_kit/data/charades-original.json"))
    C = labels(os.path.join(ROOT, "data/vtg/timelens/charades-timelens.json"))
    keys = sorted(set(O) & set(C))
    res = {"n_queries": len(keys), "median_label_length_s": {
        "O": float(np.median([O[k]["wins"][0][1] - O[k]["wins"][0][0] for k in keys])),
        "C": float(np.median([C[k]["wins"][0][1] - C[k]["wins"][0][0] for k in keys]))}, "cells": {}}
    for m in MODELS:
        for p, ds in PROMPTS.items():
            f = largest(root, m, ds)
            if not f:
                res["cells"][f"{m}|{p}"] = "missing"; continue
            rO, rC = load(f, {k: O[k] for k in keys}), load(f, {k: C[k] for k in keys})
            if len(rO) < len(keys):
                res["cells"][f"{m}|{p}"] = f"incomplete: {len(rO)} of {len(keys)}"; continue
            lens = [rO[k][2] * O[k]["d"] for k in keys if rO[k][2] == rO[k][2]]
            res["cells"][f"{m}|{p}"] = {
                "parsed_pct": round(100 * len(lens) / len(keys), 1),
                "median_pred_length_s": round(float(np.median(lens)), 2) if lens else None,
                "mIoU_O": round(100 * float(np.mean([rO[k][0] for k in keys])), 1),
                "mIoU_C": round(100 * float(np.mean([rC[k][0] for k in keys])), 1)}
    out = os.path.join(ROOT, "results/exploratory_prompt_test.json")
    json.dump(res, open(out, "w"), indent=1)
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main(*sys.argv[1:2])
