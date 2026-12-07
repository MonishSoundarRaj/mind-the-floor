# GPU run kit

Goal: the video-LLM experiments the reviewers asked for, on one rented node. Budget set by the user: **$600 total**.

1. **Video LLMs on grounding.** 8 open video LLMs under one protocol, on the same videos, under both original
   and refined (TimeLens) labels, plus NExT-GQA. Each is scored on the full set and on the blind-proof queries,
   beside the blind floors.
2. **Text-only LLM baseline at full precision** (the Mac run uses a 4-bit model).

GEBD needs no GPU any more. The EfficientGEBD Drive zip holds the authors' full-validation predictions for 28
BasicGEBD/EfficientGEBD runs, re-scored locally with `../rescore_effgebd.py` (see ../FINDINGS.md). The K400
fetcher and frame extraction are needed only if a reviewer asks for a retrained model.

## Hardware
- One of these:
  - 4x L40S 48 GB (AWS g6e.12xlarge, about $10.5/h);
  - 4x A100 80 GB (Lambda/RunPod, about $1.2 to $1.8 per GPU-hour);
  - 2x H100.
- 32+ CPU cores, 500 GB+ disk, Linux, CUDA 12.x.
- Ask before renting.

## Models
| Model | Runner | Protocol |
|---|---|---|
| TimeLens-8B, Qwen3-VL-8B-Instruct, TimeLens-7B, Qwen2.5-VL-7B-Instruct | TimeLens harness (`run_grounding.sh`) | 2 fps, min 64 / total 14,336 tokens, harness prompt |
| XiaomiMiMo/MiMo-VL-7B-RL | `eval_adapter.py --style mimo-vl` | same as Qwen2.5-VL (TimeLens App.); answer after `</think>` |
| Boshenxx/Time-R1-7B | `eval_adapter.py --style time-r1` | its own prompt ("r1") and `<answer>a to b</answer>` parsing |
| OpenGVLab/VideoChat-R1_7B | `eval_adapter.py --style videochat-r1` | its own prompt and settings (total 3,584 x 28^2 px) |
| OpenGVLab/InternVL3_5-8B-HF | `eval_adapter.py --style internvl` | TimeLens's GPT-4o protocol: 1 fps "Frame at t s:" frames, at most 64 |

**Validation first:** TimeLens Table 1 reports MiMo-VL-7B, Time-R1-7B and VideoChat-R1-7B on the refined sets
(e.g. Charades-TimeLens mIoU 39.6 / 36.6 / 33.7). Run each on `charades-timelens` first; continue only if it
lands within about 1 point.

## Timeline (wall clock, 4 GPUs)
| Hours | Work |
|---|---|
| 0 to 2 | `setup.sh` (TimeLens env, patch, videos: TimeLens-Bench 74 GB plus NExT-QA) |
| 2 to 3 | validation runs on charades-timelens for the adapter models |
| 3 to 14 | 4 harness models x 7 sets (about 2 h per model) |
| 14 to 26 | 4 adapter models x 7 sets (thinking models batched, `--batch 4`) |
| 26 to 28 | text-only LLM at full precision; `score_grounding.py` |
| 28 to 36 | buffer |

## Files
- `make_paired_sets.py` (already run): `data/*-original.json` holds original labels on exactly the TimeLens videos. `data/nextgqa-test.json` holds NExT-GQA. `data/paired_floors.json` holds the blind floors.
  - Charades: 30.6 original vs. 19.3 TimeLens.
  - ActivityNet: 33.1 vs. 18.4.
  - QVHighlights: 21.6 vs. 20.9.
  - NExT-GQA: 20.8.
- `make_hard_keys.py` (already run): `data/hard_keys.json` holds the blind-proof (video, query) keys per set, using floorcheck's blind predictors with each benchmark's train split.
- `setup.sh`: clones TimeLens, installs it, copies the paired sets, runs `patch_timelens.py` (registers 4 datasets; idempotent), and downloads the videos. **Confirm the NExT-QA mirror layout on the box.**
- `run_grounding.sh`: harness models x datasets through `scripts/eval_timelens_bench.sh`, then `score_grounding.py`.
- `eval_adapter.py`: the four other models, the same output format. Run one process per GPU (`--chunk 4 --index i`), then `cat <dataset>_*.jsonl > <dataset>.jsonl`.
  - Smoke-tested 2026-12-02 on the Air (MPS) with Qwen2.5-VL-3B (the Qwen path) and InternVL3.5-1B-HF: both write harness-format output.
  - Its `extract_time` is TimeLens's verbatim; it matches on 10 tricky answers. TimeLens's parser reads "2.5s - 3.5s" as (2, 3), and that quirk applies to every model alike.
  - On a Mac, use `--attn eager`: MPS's sdpa kernel breaks on grouped-query attention (Qwen2.5-VL, InternVL).
  - `--total_tokens` overrides the video budget, for debugging only.
- `score_grounding.py`: R1@0.3/0.5/0.7, mIoU, floor, share of the headroom above the floor, and the same on the blind-proof queries. It reads both output layouts and writes `summary.json`.
  - Validated locally: fake whole-video predictions reproduce the floors.
  - Synthetic runs in both layouts give identical results.
- `aws/`: least-privilege IAM policy, `launch.sh` and `teardown.sh` (results to S3).

## v2 run (pre-registration v2; the definitive AWS run)
- AWS Ohio (us-east-2), 8 vCPU quota: up to two g6e.xlarge per market (on-demand and spot), one L40S each.
  - Mac: `aws/launch.sh <name> [ondemand|spot]`, then `aws/pull_loop.sh <names...>` (pulls every 10 min, terminates on ALL_DONE).
  - Instance: `setup.sh`, then from `work/TimeLens`: `MODELS="<this instance's share>" bash <kit>/run_v2.sh`.
- 10 frozen models x 6 sets (Charades, ActivityNet and QVHighlights, original and TimeLens labels) = 19,820 queries per model.
- Analysis: `../headline_full.py logs/v2`. Pre-registration v2: S vs O vs C, the rival filters SHORT and MATCH, the random null, LOO, dR.
  It was validated on synthetic data, where it correctly flags a pure length effect (S does not beat SHORT).
- **Cost** (from pilot speed on an L40S: 2.6 s/query for harness models; thinking models assumed 2x):
  - 7 non-thinking models: about 108 GPU-h; 3 thinking models (Time-R1, VideoChat-R1, MiMo-VL): about 93 GPU-h. Total about 200 L40S-hours.
  - g6e.xlarge ($1.86/h): **~$370** (~$310 without QVH). g6e.12xlarge ($10.5/h for 4 GPUs): ~$530 (~$440 without QVH).
  - Single-GPU instances are cheaper per GPU-hour; run 2-4 in parallel if the quota allows.
- Order: Charades first (a replication of the exploratory pilot), then ActivityNet (confirmatory), then QVH (falsification).

## Before run_v2.sh: preflight (thinking-model speed)
- RunPod pilot: Time-R1 ~140 s/query and VideoChat-R1 ~36 s/query at batch 1, against ~3 s for harness models. Stop tokens are configured correctly.
- `bash preflight.sh` (about 15 min) prints the per-query time split and generated-token counts. If thinking models stay over 20 s/query, decide before spending:
  - try a vLLM backend for them; or
  - run them on Charades and ActivityNet only; or
  - drop them from the frozen list (and say so in prereg v2).
