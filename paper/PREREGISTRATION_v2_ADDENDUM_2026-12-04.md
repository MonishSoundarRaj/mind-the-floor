# Addendum to pre-registration v2.1 (2026-12-04, about 20:00 UTC)

Written after the Charades (replication) results were seen and **before any ActivityNet (confirmatory) or
QVHighlights (falsification) output was scored**. At the time of writing, ActivityNet runs are in progress, no
complete ActivityNet or QVHighlights prediction file exists, and the pre-registered analysis has not loaded any. The
only ActivityNet number computed so far is the instances' automatic per-job summary of a 72-query partial
VideoChat-Flash run from before the decoding fix (17.9 mIoU on those 72 queries), whose file was deleted and is being
re-run in full. The locked file
(`PREREGISTRATION_v2.md`, sha256 a356aefc004c648d9455659cf6741d1f5f144325b6a2b77951f047d44be3c6f2) is unchanged; this
addendum only fixes a scoring bug, defines what v2.1 left undefined, and declares extra analyses as exploratory. The
SHA-256 of this file is in `PREREGISTRATION_v2_ADDENDUM_2026-12-04.sha256`.

## 1. Code fixes made before confirmatory scoring
- **Unparsed answers.** When a model gives no parsable answer, the harness writes the interval [D+10, D+20]. The
  analysis loader counted that as a parsed answer, so the 95% exclusion rule could not see parse failures, and the
  length-free score gave it credit after clipping. From now on a prediction is unparsed if it is missing, has zero
  length, or starts at or after the video's end; unparsed predictions score 0 on every metric
  (`prereg_v2_analysis.load`, unit test `tests/test_load.py`). On Charades this affects at most 0.4% of answers per
  model and set, and no Charades conclusion changes (rerun in `results/prereg_v2_charades_10models.json`).
- **Memory.** The TimeLens harness runs ActivityNet with 2 DataLoader workers instead of 4 (two jobs were killed for
  running out of host memory). This changes memory use and speed only, not inputs or predictions.

## 2. Outcomes v2.1 did not cover (wording fixed now)
The three framings in v2.1 stay as written. For the other combinations on ActivityNet:
- **H1 and H3 pass, H2 fails:** "Re-annotation reorders models and a length-free score restores most of the
  agreement; across these models, predicted length alone does not account for each model's shift (H2 has low power
  at about 10 models)."
- **H1 passes, H3 passes, dose-response fails:** the length explanation is reported as not accounting for
  QVHighlights, and the abstract says so.
- **H3 passes, H1 fails:** reported under the v2.1 "H1 fails on ActivityNet" framing, with H3 as a secondary
  observation.

## 3. Dose-response thresholds (v2.1 said "near 0" and "many flips")
Dose-response passes only if all three hold: tau_b(O, C) under mIoU on QVHighlights is at least 0.3 higher than on
ActivityNet (as coded); |dTau_len| on QVHighlights is at most 0.15 (the H3 threshold); and QVHighlights has fewer than
3 robust flips (the H1 threshold). Disclosed now: on queries present in both label sets, QVHighlights windows got
longer (22.2% to 30.3% of the video), so it is not a clean null; ActivityNet's kept queries kept their windows and
its set-level change comes from replaced queries. Both facts were logged on Dec 3, before the lock.

## 4. Validity table
Added: VideoChat-Flash (TimeLens Table 1 value to be checked against the PDF; ours 40.0 on Charades C). MiMo-VL:
ours 38.5 vs 39.6 (pass). VideoChat-R1: ours 39.3 vs 33.7 (over 2.0; reported, analyses rerun without it).

## 5. Exploratory analyses declared before confirmatory scoring (reported whatever they show)
- The five models trained on neither label convention (Qwen2.5-VL-7B, Qwen3-VL-8B, VideoChat-Flash, InternVL3.5,
  LLaVA-OneVision) reported as a separate pool.
- Two-stage (models, then videos) bounds reported next to the video-bootstrap bounds; the estimand is "these models".
- Length-free variants that need no ground-truth length: a fixed-share window at the predicted centre; centre
  distance normalised by video length; and a length-only score (predicted length at the true centre).
- Length recalibration (`length_analysis.py`): one length factor per model and label set, fitted by 2-fold
  cross-fitting over videos, with and without clipping to the video.
- cIoU floors (constant centre, chosen in hindsight) and a label-only dose measure: rank agreement between O and C of
  constant-share predictions at the true centre.
- Queries with identical text in both label sets (Charades 870), where only the label timing changes.
- The 2026-model extension (`gpu_kit/eval_new.py`) and the protocol swaps, as already labelled exploratory.
