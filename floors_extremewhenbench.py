"""Content-free floors on ExtremeWhenBench (arXiv 2606.12300; hour-long videos, one interval per question), the long-video
control in Table 2. The benchmark has no training split, so the fixed window is chosen on the test set itself (an upper
bound, marked H in the paper). Published model scores are added from the paper's table (paper/NUMBERS_LEDGER.md).
Input: data/vtg_extra/extremewhenbench/test.parquet (Hugging Face min1321/extreme-when-bench, CC BY 4.0).
Writes results/floors_extremewhenbench.json.  Usage: .venv/bin/python floors_extremewhenbench.py
"""

import json, os
import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.abspath(__file__))
PUBLISHED = {"Qwen3.5-9B": 11.0, "Gemini-3.5-flash": 11.5, "Gemini-2.5-flash": 5.3, "GPT-5.4 (64f)": 1.3,
             "InternVL3.5-8B": 0.3, "LLaVA-OneVision-7B": 0.3, "LLaVA-NextVideo-7B": 0.1,
             "CLIP ViT-L/14-336 retrieval": 26.9}  # mIoU x 100, the paper's table


def mean_iou(a, b, s, e):
    """Mean IoU of the window [a, b] (fractions of each video) with the true intervals [s, e] (fractions)."""
    inter = np.clip(np.minimum(b, e) - np.maximum(a, s), 0, None)
    return float(np.mean(inter / (np.maximum(b, e) - np.minimum(a, s))))


def main():
    d = pd.read_parquet(os.path.join(ROOT, "data/vtg_extra/extremewhenbench/test.parquet"))
    D = d["video_duration_s"].to_numpy()
    se = np.stack(d["correct_interval"].to_numpy()).astype(float)
    s, e = np.clip(se[:, 0], 0, D) / D, np.clip(se[:, 1], 0, D) / D
    share = e - s
    whole = 100 * float(np.mean(share))
    grid = np.round(np.arange(0, 1.0001, 0.002), 3)
    best = max(((mean_iou(a, b, s, e), a, b) for a in grid for b in grid[(grid > a) & (grid <= a + 0.1)]))
    res = {"benchmark": "ExtremeWhenBench (arXiv 2606.12300; HF min1321/extreme-when-bench, CC BY 4.0, test parquet)",
           "n_queries": len(d), "n_videos": int(d["video_id"].nunique()), "mean_video_min": round(float(D.mean()) / 60, 1),
           "mean_moment_share_pct": round(100 * float(share.mean()), 2),
           "median_moment_share_pct": round(100 * float(np.median(share)), 2),
           "floors": {"whole video (untuned)": {"mIoU": round(whole, 2), "R@0.3": round(100 * float(np.mean(share >= 0.3)), 1)},
                      f"best fixed window [{best[1]:.3f}D, {best[2]:.3f}D] (hindsight, upper bound; no train split)":
                          {"mIoU": round(100 * best[0], 2)}},
           "published_mIoU_x100": PUBLISHED}
    print(json.dumps(res["floors"]), res["n_queries"], res["n_videos"], res["mean_video_min"])
    json.dump(res, open(os.path.join(ROOT, "results/floors_extremewhenbench.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
