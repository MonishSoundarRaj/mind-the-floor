"""GEBD scoring (floorcheck.boundaries) and `floorcheck boundaries` on tiny synthetic cases.

python -m pytest scorer/tests   (or: python scorer/tests/test_boundaries.py)
"""

import contextlib, importlib.util, io, json, os, pickle, sys, tempfile

import floorcheck
from floorcheck import boundaries as B
from floorcheck.__main__ import main

# three 10 s videos with two raters each; the third is below the official rater-consistency cut (0.3) and is skipped
GT = {"v1": {"video_duration": 10.0, "f1_consis_avg": 0.8, "substages_timestamps": [[2.0, 5.0, 8.0], [2.2, 7.9]]},
      "v2": {"video_duration": 10.0, "f1_consis_avg": 0.6, "substages_timestamps": [[3.0, 6.0], [3.1, 6.2, 9.0]]},
      "v3": {"video_duration": 10.0, "f1_consis_avg": 0.1, "substages_timestamps": [[1.0], [9.0]]}}


def test_one_package():
    """The GEBD scorer ships inside floorcheck: no separate top-level gebd_eval package."""
    assert floorcheck.boundaries is B and callable(B.report)
    assert importlib.util.find_spec("gebd_eval") is None


def test_exact_first_rater_scores_one():
    pred = {v: list(g["substages_timestamps"][0]) for v, g in GT.items()}
    assert B.official_f1(GT, pred, 0.05) == 1.0  # best rater per video, official rule
    assert B.official_f1(GT, pred, 0.05, "mean") < 1.0  # the second rater disagrees


def test_tolerance_is_relative_to_duration():
    pred = {"v1": [2.4, 5.4, 8.4], "v2": [3.4, 6.4]}  # 0.4 s off on a 10 s video
    assert B.official_f1(GT, pred, 0.05) == 1.0  # 0.05 x 10 s = 0.5 s window
    assert B.official_f1(GT, pred, 0.02) < 1.0  # 0.2 s window


def test_cli_matches_report():
    d = tempfile.mkdtemp(prefix="floorcheck_gebd_")
    gt_p, pred_p = os.path.join(d, "gt.pkl"), os.path.join(d, "pred.pkl")
    pickle.dump(GT, open(gt_p, "wb"))
    pred = {"v1": [2.0, 5.5], "v2": [3.0, 6.0, 9.5]}
    pickle.dump(pred, open(pred_p, "wb"))
    want = json.loads(json.dumps(B.report(GT, pred), default=float))
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        main(["boundaries", "--gt", gt_p, "--pred", pred_p, "--json", "-"])
    assert json.loads(out.getvalue()) == want
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        main(["boundaries", "--gt", gt_p, "--pred", pred_p])
    text = out.getvalue()
    assert f"official F1@0.05       {want['official_F1@0.05']:.3f}" in text and "normalized" in text
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        main(["boundaries", "--gt", gt_p])  # no predictions: the no-video floor only
    assert out.getvalue().startswith("no-video floor")


if __name__ == "__main__":
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from test_score import run_all
    sys.exit(1 if run_all(dict(globals())) else 0)
