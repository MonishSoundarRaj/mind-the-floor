"""Unit tests for `floorcheck score` on tiny synthetic cases.

Run with `python -m pytest scorer/tests` or `python scorer/tests/test_score.py`.
"""

import atexit, contextlib, io, json, os, shutil, sys, tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))  # the source tree, so the tests run without installing

import numpy as np
from floorcheck.score import score, first_span, ciou, video_half, ALPHAS, CITE
from floorcheck.formats import video_id, norm_query, parse_text
from floorcheck.__main__ import main

TMP = tempfile.mkdtemp(prefix="floorcheck_test_")
atexit.register(shutil.rmtree, TMP, ignore_errors=True)


def write(name, obj, jsonl=False):
    path = os.path.join(TMP, name)
    with open(path, "w") as f:
        if jsonl:
            f.write("".join(json.dumps(r) + "\n" for r in obj))
        else:
            json.dump(obj, f)
    return path


def harness(rows):
    """TimeLens harness lines from (video file, query, label span, predicted timestamps)."""
    return [{f"{v}>>>{q}>>>{span}": {"timestamps": ts, "answers": "", "duration": 0}} for v, q, span, ts in rows]


def close(a, b, tol=1e-9):
    return abs(a - b) <= tol


# ------------------------------------------------------------------------------------------- the unparsed rule

def test_first_span_rule():
    d = 30.0
    assert first_span([[5.0, 10.0]], d) == (5.0, 10.0)
    assert first_span([[40.0, 50.0]], d) is None    # harness no-answer fallback [D+10, D+20]
    assert first_span([[30.0, 35.0]], d) is None    # starts exactly at the video end
    assert first_span([[29.0, 40.0]], d) == (29.0, 40.0)  # starts inside: parsed, not clipped
    assert first_span([[7.0, 7.0]], d) is None      # zero length
    assert first_span([[8.0, 6.0]], d) is None      # negative length
    assert first_span([], d) is None and first_span(None, d) is None
    assert first_span([None, [5.0, 10.0]], d) is None  # a malformed first span is not replaced by the second
    assert first_span([[5.0, 10.0], [20.0, 25.0]], d) == (5.0, 10.0)  # only the first span counts


def test_unparsed_score_zero_and_count_against_parse_rate():
    qs = "abcdefgh"
    gt = write("u_gt.json", {"v1": {"duration": 30.0, "spans": [[5, 10]] * 8, "queries": list(qs)}})
    pred = write("u_pred.jsonl", harness([
        ("v1.mp4", "a", "[5, 10]", [[5.0, 10.0]]),    # exact
        ("v1.mp4", "b", "[5, 10]", [[40.0, 50.0]]),   # fallback
        ("v1.mp4", "c", "[5, 10]", [[7.0, 7.0]]),     # zero length
        ("v1.mp4", "d", "[5, 10]", []),               # nothing
        ("v1.mp4", "e", "[5, 10]", [[8.0, 6.0]]),     # reversed
        ("v1.mp4", "f", "[5, 10]", [[30.0, 35.0]]),   # starts at D
        ("v1.mp4", "g", "[5, 10]", [[29.0, 40.0]]),   # parsed, misses
    ]), jsonl=True)                                    # "h" has no prediction at all
    r = score([pred], gt)
    m = r["metrics"]
    assert r["n_queries"] == 8 and r["n_predicted"] == 7 and r["n_missing"] == 1 and r["n_parsed"] == 2
    assert close(m["parse_rate"], 25.0)
    assert close(m["mIoU"], 100 / 8) and close(m["R@0.5"], 100 / 8) and close(m["cIoU"], 100 / 8)
    assert close(m["centre_score"], 100 * (1 + (1 - abs(34.5 - 7.5) / 30)) / 8)
    # length error and share average over the two parsed predictions only
    assert close(m["length_error"], (0.0 + abs(np.log(11 / 5))) / 2)
    assert close(m["pred_share"], (5 / 30 + 11 / 30) / 2)


# ----------------------------------------------------------------------------------------------- IoU and cIoU

def test_official_iou_is_not_clipped():
    gt = write("c_gt.json", {"v1": {"duration": 30.0, "spans": [[0, 10]], "queries": ["q"]}})
    pred = write("c_pred.jsonl", harness([("v1.mp4", "q", "[0, 10]", [[-5.0, 5.0]])]), jsonl=True)
    m = score([pred], gt)["metrics"]
    assert close(m["mIoU"], 100 * 5 / 15)  # clipped to [0, 5] it would be 50
    assert close(m["cIoU"], 50.0)          # cIoU: [-5, 5] centred at 0, clipped to [0, 5], IoU 5/10


def test_ciou_tiny_cases():
    g, d = (10.0, 20.0), 100.0
    assert close(ciou((12.0, 14.0), g, d), 8 / 12)   # centre 13 -> [8, 18]
    assert close(ciou((14.0, 16.0), g, d), 1.0)      # right centre, wrong length -> 1
    assert close(ciou((0.0, 100.0), g, d), 0.0)      # centre 50 -> [45, 55]
    assert close(ciou((0.0, 2.0), (0.0, 10.0), d), 0.6)  # centre 1 -> [-4, 6] clipped to [0, 6]
    # the best of several ground-truth windows
    gt = write("m_gt.json", {"v1": {"duration": 100.0, "spans": [[10, 20]], "queries": ["q"],
                                    "all_windows": [[[10, 20], [50, 60]]]}})
    pred = write("m_pred.jsonl", harness([("v1.mp4", "q", "[10, 20]", [[54.0, 56.0]])]), jsonl=True)
    m = score([pred], gt)["metrics"]
    assert close(m["cIoU"], 100.0) and close(m["mIoU"], 20.0) and close(m["centre_score"], 100.0)


# ------------------------------------------------------------------------------------------ length calibration

def _calib_case(name, pred_for):
    vids = [f"vid{i:03d}" for i in range(60)]
    gt = write(f"{name}_gt.json", {v: {"duration": 100.0, "spans": [[40, 60]], "queries": ["q"]} for v in vids})
    pred = write(f"{name}_pred.jsonl", harness([(v + ".mp4", "q", "[40, 60]", [pred_for(v)]) for v in vids]),
                 jsonl=True)
    return score([pred], gt), vids


def test_length_calibration_recovers_a_constant_factor():
    r, _ = _calib_case("lc", lambda v: [30.0, 70.0])  # right centre, twice too long
    m = r["metrics"]
    assert close(m["mIoU"], 50.0)
    assert close(m["length_calibrated_mIoU"], 100.0, 1e-6)
    assert all(close(f, 0.5, 1e-9) for f in r["length_calibration"]["factors"].values())
    assert close(m["length_error"], np.log(2)) and close(m["cIoU"], 100.0)


def test_length_calibration_is_cross_fitted():
    # fold 0 predicts twice too long, fold 1 twice too short: each fold gets the other fold's factor
    r, vids = _calib_case("cf", lambda v: [30.0, 70.0] if video_half(v) == 0 else [45.0, 55.0])
    f = r["length_calibration"]["factors"]
    assert close(f["fold 0 (fitted on fold 1)"], 2.0, 1e-9) and close(f["fold 1 (fitted on fold 0)"], 0.5, 1e-9)
    # [30, 70] x 2 -> [10, 90]: IoU 0.25; [45, 55] x 0.5 -> [47.5, 52.5]: IoU 0.25 (an in-sample fit would give 100)
    assert close(r["metrics"]["length_calibrated_mIoU"], 25.0, 1e-6)
    assert 0 < sum(video_half(v) for v in vids) < len(vids)


def test_calibration_is_clipped_to_the_video():
    # predictions [0, 20] for ground truth [0, 40]: factor 2 gives [-10, 30] unclipped but [0, 30] clipped
    vids = [f"w{i}" for i in range(40)]
    gt = write("cl_gt.json", {v: {"duration": 100.0, "spans": [[0, 40]], "queries": ["q"]} for v in vids})
    pred = write("cl_pred.jsonl", harness([(v + ".mp4", "q", "[0, 40]", [[0.0, 20.0]]) for v in vids]), jsonl=True)
    m = score([pred], gt)["metrics"]
    best = max(min(40, 10 + 10 * a) / max(40, 10 + 10 * a) for a in ALPHAS)  # clipped: [0, 10 + 10a] vs [0, 40]
    assert close(m["length_calibrated_mIoU"], 100 * best, 1e-6) and m["length_calibrated_mIoU"] > 99


# ------------------------------------------------------------------------------------------------------ floors

def test_floors_and_floor_normalised_score():
    vids = [f"f{i}" for i in range(10)]
    gt = write("f_gt.json", {v: {"duration": 100.0, "spans": [[0, 50]], "queries": ["q"]} for v in vids})
    pred = write("f_pred.jsonl", harness([(v + ".mp4", "q", "[0, 50]", [[0.0, 50.0]]) for v in vids]), jsonl=True)
    r = score([pred], gt)
    assert close(r["floors"]["whole video [0, D]"]["mIoU"], 50.0)
    assert r["floor_used"]["name"] == "whole video [0, D]"  # no --train: the hindsight window is not used
    hind = [n for n in r["floors"] if n.startswith("fixed window")][0]
    assert r["floors"][hind]["fitted_on"].startswith("test (hindsight") and close(r["floors"][hind]["mIoU"], 100.0)
    assert close(r["metrics"]["floor_normalised_mIoU"], 1.0)  # (100 - 50) / (100 - 50)
    cc = [n for n in r["floors"] if n.startswith("constant centre")][0]
    assert cc.startswith("constant centre 0.25") and close(r["floors"][cc]["cIoU"], 100.0)
    # with a training split the fixed window is fitted there and becomes eligible as the floor
    tr = write("f_train.json", {f"t{i}": {"duration": 100.0, "spans": [[0, 40]], "queries": ["person opens the door"]}
                                for i in range(5)})
    r2 = score([pred], gt, train_path=tr)
    assert "fixed window [0.00, 0.40] (train)" in [n + " (" + f["fitted_on"] + ")" for n, f in r2["floors"].items()]
    assert r2["floor_used"]["name"] in ("fixed window [0.00, 0.40]", "text kNN") and "text kNN" in r2["floors"]
    assert close(r2["floor_used"]["mIoU"], 80.0, 1e-6) and close(r2["metrics"]["floor_normalised_mIoU"], 1.0, 1e-9)


# ----------------------------------------------------------------------------------------------------- formats

def test_ids_queries_and_text_parsing():
    assert video_id("data/charades/3MSZA.mp4") == "3MSZA" and video_id("3MSZA") == "3MSZA"
    assert video_id("j7rJstUseKg_360.0_510.0") == "j7rJstUseKg_360.0_510.0"  # only video extensions are dropped
    assert norm_query("  person  opens the door. ") == "person opens the door"
    assert parse_text("The event happens in 10.5 - 20 seconds.") == [[10.5, 20.0]]
    assert parse_text("<think>maybe 1 - 2</think>The event happens in 10 to 20 seconds") == [[10.0, 20.0]]
    assert parse_text("From 0:05 to 1:10.") == [[5.0, 70.0]]
    assert parse_text("no idea") == []


def test_generic_rows_text_and_spans():
    gt = write("g_gt.jsonl", [{"video": "a.mp4", "query": "q1", "duration": 30, "span": [5, 10]},
                              {"video": "b", "query": "q2", "duration": 30, "spans": [[0, 3], [20, 30]]}], jsonl=True)
    pred = write("g_pred.json", [{"video": "videos/a.mp4", "query": "q1.", "answer": "It happens in 5 - 10 seconds"},
                                 {"video": "b", "query": "q2", "pred": [20, 30]}])
    r = score([pred], gt)
    assert r["inputs"]["pred_format"] == "generic" and r["inputs"]["gt_format"] == "generic"
    assert close(r["metrics"]["mIoU"], 100.0) and r["n_parsed"] == 2


def test_lmms_eval_logged_samples():
    # the per-sample record lmms-eval writes with --log_samples for timelens_charades (doc removed, metric entries
    # keyed '<video_path>>>><query>>>><span>' -> raw answer)
    gt = write("l_gt.json", {"v1": {"duration": 30.0, "spans": [[5, 10], [12, 20]], "queries": ["a man sits.", "b"]}})
    samples = []
    for i, (q, span, ans) in enumerate((("a man sits.", [[5, 10]], "The event happens in 5 - 10 seconds."),
                                        ("b", [[12, 20]], "I cannot tell."))):
        key = f"charades/v1.mp4>>>{q}>>>{span}"
        samples.append({"doc_id": i, "filter": "none", "target": str(span), "filtered_resps": ans,
                        "token_counts": [None], "doc_hash": "x", "input": "prompt",
                        **{f"timelens_{m}": {key: ans} for m in ("IOU@3", "IOU@5", "IOU@7", "mIOU")}})
    pred = write("samples_timelens_charades.jsonl", samples, jsonl=True)
    r = score([pred], gt)
    assert r["inputs"]["pred_format"] == "lmms-eval" and r["n_predicted"] == 2 and r["n_parsed"] == 1
    assert close(r["metrics"]["mIoU"], 50.0) and close(r["metrics"]["parse_rate"], 50.0)


def test_harness_chunks_merge_and_label_version_warning():
    gt = write("h_gt.json", {"v1": {"duration": 30.0, "spans": [[5, 10], [12, 20]], "queries": ["a", "b"]}})
    p0 = write("h_0.jsonl", harness([("v1.mp4", "a", "[5, 10]", [[5.0, 10.0]])]), jsonl=True)
    p1 = write("h_1.jsonl", harness([("v1.mp4", "b", "[1, 2]", [[12.0, 20.0]])]), jsonl=True)
    r = score([p0, p1], gt)
    assert close(r["metrics"]["mIoU"], 100.0)
    assert any("another label version" in n for n in r["notes"])  # query b was run with label span [1, 2]


def test_bootstrap_intervals():
    vids = [f"b{i}" for i in range(30)]
    gt = write("b_gt.json", {v: {"duration": 100.0, "spans": [[40, 60]], "queries": ["q", "r"]} for v in vids})
    rng = np.random.default_rng(1)
    rows = [(v + ".mp4", q, "[40, 60]", [[float(s), float(s) + 20]]) for v in vids for q, s in
            zip("qr", rng.uniform(25, 55, 2))]
    pred = write("b_pred.jsonl", harness(rows), jsonl=True)
    r1, r2 = score([pred], gt, bootstrap=200, seed=3), score([pred], gt, bootstrap=200, seed=3)
    assert r1["ci95"] == r2["ci95"]
    for k in ("mIoU", "cIoU", "R@0.5", "length_calibrated_mIoU", "floor_normalised_mIoU", "centre_score"):
        lo, hi = r1["ci95"][k]
        assert lo <= r1["metrics"][k] + 1e-9 and r1["metrics"][k] <= hi + 1e-9, k
    assert "whole video [0, D]" in r1["ci95"]["floors"]


def test_cli_json_and_latex():
    gt = write("x_gt.json", {"v1": {"duration": 30.0, "spans": [[5, 10]], "queries": ["a"]}})
    pred = write("x_pred.jsonl", harness([("v1.mp4", "a", "[5, 10]", [[5.0, 10.0]])]), jsonl=True)
    out = os.path.join(TMP, "x.json")
    so, se = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(so), contextlib.redirect_stderr(se):
        main(["score", "--pred", pred, "--gt", gt, "--json", out, "--latex", "--name", "My_Model"])
    lines = so.getvalue().strip().splitlines()
    assert lines[0] == CITE == '% floorcheck: cite "Mind the Floor" (arXiv, 2026)'
    assert lines[-1] == r"My\_Model & 100.0 & 100.0 & 1.000 & 100.0 & 100.0 & 100.0 \\", lines[-1]
    assert "Official score" in se.getvalue()  # the table goes to stderr when --latex is given
    assert json.load(open(out))["metrics"]["mIoU"] == 100.0


def run_all(namespace):
    import traceback, unittest
    failed = 0
    for name, fn in list(namespace.items()):
        if name.startswith("test_") and callable(fn):
            try:
                fn()
                print(f"ok    {name}")
            except unittest.SkipTest as e:
                print(f"skip  {name}: {e}")
            except Exception:
                failed += 1
                print(f"FAIL  {name}")
                traceback.print_exc()
    print("all passed" if not failed else f"{failed} failed")
    return failed


if __name__ == "__main__":
    sys.exit(1 if run_all(dict(globals())) else 0)
