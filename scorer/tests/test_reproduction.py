"""Reproduction tests: `floorcheck score` on the paper's real prediction and label files must give the paper's numbers.

Needs the Mind the Floor repository data (results/aws, gpu_kit/data, data/vtg/timelens); skipped when absent.
Set FLOORCHECK_REPO to point elsewhere. Run with `python -m pytest scorer/tests` or
`python scorer/tests/test_reproduction.py`.
"""

import glob, json, os, re, sys, unittest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
REPO = os.environ.get("FLOORCHECK_REPO", os.path.dirname(os.path.dirname(HERE)))

from floorcheck.score import score

O_GT = os.path.join(REPO, "gpu_kit/data/charades-original.json")
C_GT = os.path.join(REPO, "data/vtg/timelens/charades-timelens.json")
TRAIN = os.path.join(REPO, "gpu_kit/data/charades-sta-train.json")


def need(*paths):
    for p in paths:
        if not os.path.exists(p):
            raise unittest.SkipTest(f"missing {p}")


def pred_file(model, dataset):
    """The largest file when a model/dataset appears under several instance folders (a failed attempt on another
    instance leaves a small file), as the paper's analysis scripts choose."""
    fs = glob.glob(os.path.join(REPO, "results/aws", "*", model, f"{dataset}.jsonl"))
    if not fs:
        raise unittest.SkipTest(f"no predictions for {model} / {dataset}")
    return max(fs, key=os.path.getsize)


def test_timelens8b_on_charades_timelens():
    need(C_GT)
    m = score([pred_file("TimeLens-8B", "charades-timelens")], C_GT)["metrics"]
    assert round(m["mIoU"], 1) == 55.4, m["mIoU"]
    assert round(m["cIoU"], 1) == 56.1, m["cIoU"]
    assert m["parse_rate"] == 100.0


def test_qwen25vl_on_charades_original():
    need(O_GT)
    m = score([pred_file("Qwen2.5-VL-7B-Instruct", "charades-original")], O_GT)["metrics"]
    assert round(m["mIoU"], 1) == 54.7, m["mIoU"]


def test_whole_video_floor_on_charades_original():
    need(O_GT)
    r = score([pred_file("Qwen2.5-VL-7B-Instruct", "charades-original")], O_GT)
    assert round(r["floors"]["whole video [0, D]"]["mIoU"], 1) == 27.0
    assert r["floor_used"]["name"] == "whole video [0, D]"
    # cIoU floors quoted in the paper's review log: 18.9 at the video centre, 29.1 at the best constant centre
    assert round(r["floors"]["whole video [0, D]"]["cIoU"], 1) == 18.9
    cc = [f for n, f in r["floors"].items() if n.startswith("constant centre")][0]
    assert round(cc["cIoU"], 1) == 29.1


def test_train_fitted_floors_match_the_grounding_subcommand():
    need(O_GT, TRAIN)
    r = score([pred_file("Qwen2.5-VL-7B-Instruct", "charades-original")], O_GT, train_path=TRAIN)
    f = r["floors"]
    assert round(f["fixed window [0.00, 0.46]"]["mIoU"], 2) == 30.57 and f["fixed window [0.00, 0.46]"]["fitted_on"] == "train"
    assert round(f["text kNN"]["mIoU"], 2) == 28.14  # the same with scikit-learn and with the NumPy TF-IDF
    assert r["floor_used"]["name"] == "fixed window [0.00, 0.46]"


def test_videochat_r1_length_calibration_matches_length_analysis():
    ref_path = os.path.join(REPO, "results/length_analysis.json")
    need(O_GT, C_GT, ref_path)
    ref = json.load(open(ref_path))["charades"]["per_model"]["VideoChat-R1_7B"]
    for lab, ds, gt in (("O", "charades-original", O_GT), ("C", "charades-timelens", C_GT)):
        m = score([pred_file("VideoChat-R1_7B", ds)], gt)["metrics"]
        # "mIoU_recal_clip": recalibrated (2-fold by video) and clipped to the video
        assert abs(m["length_calibrated_mIoU"] - ref[lab]["mIoU_recal_clip"]) < 1e-9, (lab, m, ref[lab])
        assert abs(m["mIoU"] - ref[lab]["mIoU"]) < 1e-9
        assert abs(m["length_error"] - ref[lab]["log_len_err"]) < 1e-9
    assert round(ref["O"]["mIoU_recal_clip"], 1) == 56.4 and round(ref["C"]["mIoU_recal_clip"], 1) == 40.6


def test_extract_time_is_verbatim():
    src = os.path.join(REPO, "gpu_kit/eval_adapter.py")
    need(src)
    block = lambda text: re.search(r"(def extract_time\(paragraph\):.*?return \[list\(t\) for t in timestamps\])",
                                   text, re.S).group(1)
    import floorcheck._timelens_parse as tp  # the installed copy, wherever the tests run from
    ours = open(tp.__file__).read()
    assert block(ours) == block(open(src).read())


if __name__ == "__main__":
    from test_score import run_all
    sys.exit(1 if run_all(dict(globals())) else 0)
