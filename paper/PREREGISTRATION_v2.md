# Pre-registration v2.1: the AWS run (label convention and model rankings)

Locked before any AWS output is scored. The SHA-256 of this file is in `PREREGISTRATION_v2.sha256`; the commit that adds
both is the timestamp. v1 (`PREREGISTRATION.md`, sha256 8b47e778...ff2f3e) governed only the exploratory RunPod run.

## What the exploratory run showed (Charades, 4 models, one protocol; VTG_FINDINGS.md)
- Original labels (O) and TimeLens labels (C) nearly reverse the ranking: tau_b(O, C) = -0.67.
- The blind-proof subset S did not move the ranking toward C: dTau = 0.00 (v1 framing: "filtering does not replace
  re-annotation").
- Models trained on TimeLens-style labels predict shorter moments (mean share of the video 0.18) than plain Qwen models
  (0.20 to 0.24), and C's moments are shorter than O's (Charades 27.6% -> 18.9% of the video).
- So this run tests one explanation: **the ranking a benchmark gives depends on its moment-length convention, and a
  length-free score removes most of the disagreement.** ActivityNet is confirmatory; Charades is a replication.

## Models (frozen; 10 models, 5 vision/LLM families)
| Family | Models |
|---|---|
| Qwen2.5-VL | Qwen2.5-VL-7B, Time-R1-7B, VideoChat-R1-7B, MiMo-VL-7B-RL, TimeLens-7B |
| Qwen3-VL | Qwen3-VL-8B, TimeLens-8B |
| UMT + Qwen2 | VideoChat-Flash-Qwen2-7B (res448) |
| InternViT + Qwen3 | InternVL3.5-8B |
| SigLIP + Qwen2 | LLaVA-OneVision-7B |

- Prompts and parsing: TimeLens harness for the TimeLens/Qwen models; each other model's own grounding prompt and
  parser (`gpu_kit/eval_adapter.py`). Greedy decoding. One L40S per run.
- **Exclusion** only for run failure (crash, or under 95% of queries parsed), never for score.
- **Thinking models** (Time-R1, VideoChat-R1, MiMo-VL): a speed check runs before their jobs. If one cannot finish
  Charades and ActivityNet within the $600 budget, it is dropped on speed alone, before any of its outputs are scored,
  and the drop is reported.
- **Flagged:** trained on TimeLens-style labels (TimeLens-7B/8B); trained on Charades train (Time-R1, VideoChat-R1).
- **Primary pool:** all included models. Every test is also reported without the TimeLens-trained models.

## Sets and scores
- O: all original-label queries (Charades 3,679; ActivityNet 5,196; QVHighlights 1,541).
  C: all TimeLens-label queries (3,363; 4,500; 1,541). Same videos, all run by us.
- Validity check: our TimeLens-8B on Charades C within 1.0 mIoU of TimeLens Table 1 (55.2). Every other model with a
  published C number: gaps over 2.0 mIoU are reported, and the analysis is rerun without that model.
- mIoU: mean temporal IoU x 100.
- **Length-free score, cIoU:** move a window of the ground-truth length to the predicted centre,
  `[c - L/2, c + L/2]` with `c = (ps + pe) / 2` and `L = ge - gs`, clipped to the video; cIoU = IoU of that window
  with the ground truth. It keeps where the model looked and drops how long it said the moment lasts.
- Predicted share p_m: a model's mean (pe - ps) / duration on a set.
- Standing gap: Delta_m = z_C(m) - z_O(m), where z standardises mIoU across the included models within each label set.

## Hypotheses (ActivityNet confirmatory; Charades replication; QVHighlights falsification)
**H1. Label sets reorder models.** At least 3 pairs flip robustly: A > B on O and B > A on C, each difference with a
95% video-bootstrap CI excluding 0 (2,000 draws). At least 1 of those pairs has no TimeLens-trained model.

**H2. Predicted length explains the gap.** Spearman rho(p_m on O, Delta_m) < 0 over the primary pool, with all of:
one-sided permutation p < 0.05 over models (100,000 permutations); video-bootstrap 95% lower bound of -rho > 0;
rho < 0 in every leave-one-model-out set.

**H3. A length-free score restores agreement.** dTau_len = tau_b(O, C under cIoU) - tau_b(O, C under mIoU).
Success requires all of:
1. dTau_len >= 0.15 and at least 3 fewer discordant pairs;
2. video-bootstrap one-sided 95% lower bound of dTau_len > 0, and dTau_len > 0 in every leave-one-model-out set;
3. tau_b(O, C under cIoU) >= 0.5 with its bootstrap lower bound > 0. (A noisier score alone would pull a negative tau
   toward 0, not to agreement.)
4. cIoU is reliable: split-half tau_b of the cIoU ranking (random video halves, 200 splits, median) >= 0.6 on O and on C.

**Dose-response.** QVHighlights barely changes its length convention (21.5% -> 20.9%), so it should show tau_b(O, C) at
least 0.3 higher than ActivityNet's under mIoU, and dTau_len near 0. Many flips on QVH count against the explanation.

## Secondary (reported whatever they show; Holm-corrected if called significant)
- The v1/v2-draft blind-proof test, unchanged: dTau = tau_b(S, C) - tau_b(O, C), with S, S', rivals SHORT and MATCH, the
  random-subset null and leave-one-model-out. Charades exploratory value: 0.00.
- Charades on matched queries only (same query text in O and C, TF-IDF sim >= 0.9), where only re-timing differs.
- Each model's predicted length and centre distributions on O vs C; per-pair CIs for every flip.
- Leave-one-model-out for H1; the two-stage bootstrap (models, then videos) bounds for H2 and H3.
- Yuan et al.'s dR@n,IoU@m on O, as a published bias-aware baseline.

## Fixed framing
- **H1, H2, H3 pass:** "Benchmark rankings follow the label set's length convention; a length-free score largely removes
  the disagreement between original and re-annotated labels."
- **H1 passes, H3 fails:** "Re-annotation reorders models, and the reordering is not a length artifact": the cleaned
  labels carry real timing information. This supports TimeLens's correction and is reported as such.
- **H1 fails on ActivityNet:** "Under one protocol, original and re-annotated labels largely agree"; the published flips
  are partly a protocol artifact.
- Charades results are a replication of the exploratory run and cannot rescue a failed ActivityNet test.

## Amendment log
- **v2.1 (2026-12-04, before any AWS job finished).** v2 (sha256 5ddd0841...8050c) was tested on simulated models
  (`prereg_v2_analysis.py` on synthetic predictions over the real Charades labels) and two criteria misbehaved:
  - H2 on raw mIoU gaps passed when every model predicted the same length: better models lose more points in absolute
    terms, and clipping at video edges ties their predicted share to their quality. Now: standardised gaps, plus a
    permutation test over models.
  - H3's two-stage bootstrap bound was exactly 0 even with a strong simulated length effect, because resampled model
    sets often repeat models and leave no flipped pair. Now: video bootstrap with models fixed, plus every
    leave-one-model-out set. The two-stage bounds are still reported.
  - With these, a simulated length effect passes H1 and H3 and a simulated no-length effect fails all three.
    H2 did not pass the 6-model simulation, so it is underpowered at about 10 models; that is accepted, not tuned.
