"""Re-score the 28 BasicGEBD / EfficientGEBD models from the authors' released output folders.

The EfficientGEBD checkpoint zip (Drive file 1S4M-xnKpjWFGBimcRYzlEDFhDsWQWF_-) holds each run's
per-epoch validation predictions (model_pred_dict_epochXX.pkl: per video, frame_idx and per-head
scores). Fetched with data/published/efficientgebd/drive_zip.py; best epoch per run from its
metrics.txt (best_epochs.json). Boundaries follow the authors' utils/eval.py
get_idx_from_score_by_threshold (centre of each run of frames scoring >= threshold), with each run's
TEST.THRESHOLD (active train.sh block, else its config yaml). Frame index / clip fps = seconds, as
for DDM-Net in rescore.py. Scored with floorcheck.boundaries (official GT built by prepare_k400_release).

Output: results/effgebd_rescore.json and a table on stdout.
"""

import json, os, pickle, re, sys
import numpy as np

ROOT = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(ROOT, "data/published/efficientgebd")
sys.path.insert(0, os.path.join(ROOT, "scorer"))
from floorcheck import boundaries as M  # noqa: E402


class NoGlobals(pickle.Unpickler):
    def find_class(self, module, name):
        raise pickle.UnpicklingError(f"blocked {module}.{name}")


def threshold_for(run):
    sh = open(os.path.join(SRC, "zip/output", run, "scripts/train.sh")).read()
    active = "\n".join(l for l in sh.splitlines() if l.strip() and not l.lstrip().startswith("#"))
    m = re.search(r"TEST\.THRESHOLD\s+([\d.]+)", active)
    if m:
        return float(m[1]), "train.sh"
    y = open(os.path.join(SRC, "zip/output", run, "scripts/baseline_end_to_end_diff_former.yaml")).read()
    return float(re.search(r"THRESHOLD:\s*([\d.]+)", y)[1]), "yaml"


def boundaries(frame_idx, scores, thr):
    idx, s = np.asarray(frame_idx), np.asarray(scores)
    out, run = [], []
    for i in range(len(s)):
        if s[i] >= thr:
            run.append(i)
        elif run:
            out.append(idx[round(np.mean(run))])
            run = []
    if run:
        out.append(idx[round(np.mean(run))])
    return out


def predictions(run, epoch, thr, gt):
    with open(os.path.join(SRC, "zip/output", run, f"model_pred_dict_epoch{epoch:02d}.pkl"), "rb") as f:
        res = NoGlobals(f, encoding="latin1").load()
    pred = {}
    for vid, r in res.items():
        if vid in gt:
            pred[vid] = list(np.asarray(boundaries(r["frame_idx"], r["scores"][0], thr)) / float(gt[vid]["fps"]))
    return pred, len(res)


def main():
    gt = M.load_gt(os.path.join(ROOT, "data/gebd_official/export/k400_mr345_val_min_change_duration0.3.pkl"))
    runs = json.load(open(os.path.join(SRC, "best_epochs.json")))
    rows = []
    for r in sorted(runs, key=lambda r: -r["F1"]):
        thr, where = threshold_for(r["model"])
        pred, n_pred = predictions(r["model"], r["best_epoch"], thr, gt)
        rep = M.report(gt, pred)
        row = {"run": r["model"], "epoch": r["best_epoch"], "threshold": thr, "threshold_from": where,
               "videos_predicted": n_pred, "videos_scored": len(pred), "logged_F1": r["F1"], **rep}
        rows.append(row)
        ns = rep["normalized_strict"]
        print(f'{r["model"]:20s} thr {thr:.2f} ({where:8s}) logged {r["F1"]:.4f}  ours F1@.05 {rep["official_F1@0.05"]:.4f}'
              f'  avgF1 {rep["avg_F1@0.05:0.5"]:.4f}  rater-mean {rep["rater_mean_F1@0.05"]:.4f}  F1@.02 {rep["F1@0.02"]:.4f}'
              f'  norm {json.dumps(ns)[:90]}', flush=True)
    json.dump(rows, open(os.path.join(ROOT, "results/effgebd_rescore.json"), "w"), indent=1, default=float)


if __name__ == "__main__":
    main()
