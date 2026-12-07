#!/bin/bash
# Definitive run (pre-registration v2): every model on every query of the original (O) and TimeLens (C) label sets,
# Charades first, then ActivityNet (confirmatory), then QVHighlights (falsification). S, the rival filters and the
# nulls are subsets of O, so nothing else needs running. Resumable: a finished (model, dataset) pair is skipped.
# Usage (TimeLens root, TimeLens venv active): GPUS=0,1,2,3 S3=s3://<your-bucket> bash run_v2.sh
set -uo pipefail
KIT="$(cd "$(dirname "$0")" && pwd)"
GPUS=${GPUS:-0}; IFS=, read -ra G <<< "$GPUS"; N=${#G[@]}
S3=${S3:-}
OUT=./logs/v2; mkdir -p $OUT
export PYTHONPATH="./:${PYTHONPATH:-}"
export TIMELENS_WORKERS=${TIMELENS_WORKERS:-4}  # harness DataLoader workers; 10 overflows a 32 GB host (patch_timelens.py)
DATASETS=${DATASETS:-"charades-original charades-timelens activitynet-original activitynet-timelens qvhighlights-original qvhighlights-timelens"}
# kind:style:model   (harness = TimeLens's own eval; adapter styles in eval_adapter.py; frozen list, v2 order)
MODELS=${MODELS:-"harness:-:Qwen/Qwen2.5-VL-7B-Instruct adapter:time-r1:Boshenxx/Time-R1-7B adapter:videochat-r1:OpenGVLab/VideoChat-R1_7B harness:-:TencentARC/TimeLens-7B adapter:mimo-vl:XiaomiMiMo/MiMo-VL-7B-RL harness:-:Qwen/Qwen3-VL-8B-Instruct harness:-:TencentARC/TimeLens-8B adapter:videochat-flash:OpenGVLab/VideoChat-Flash-Qwen2-7B_res448 adapter:internvl:OpenGVLab/InternVL3_5-8B-HF adapter:llava-ov:llava-hf/llava-onevision-qwen2-7b-ov-hf"}

log() { echo "$(date -u +%FT%TZ) $*" | tee -a $OUT/progress.log; }
for d in $DATASETS; do
  for spec in $MODELS; do
    kind=${spec%%:*}; rest=${spec#*:}; style=${rest%%:*}; m=${rest#*:}; tag=$(basename $m)
    # proto: exploratory protocol swap, an adapter style run on another model; own folder so it never shadows the
    # pre-registered output of the same model (e.g. Qwen2.5-VL-7B-Instruct@time-r1)
    [ $kind = proto ] && tag="$(basename $m)@$style"
    # new:<style>-check: rerun a pre-registered model through eval_new.py (engine check), own folder "<model>@vllm"
    if [ $kind = new ] && [[ $style == *-check ]]; then tag="$(basename $m)@vllm"; style=${style%-check}; fi
    dst=$OUT/$tag/$d.jsonl
    [ -s $dst ] && { log "skip $tag $d (done)"; continue; }
    mkdir -p $OUT/$tag; log "start $tag $d"
    if [ $kind = new ]; then  # exploratory 2026-model extension (eval_new.py, .venv-new; not the pre-registered pool)
      free=$(df --output=avail -BG / | tail -1 | tr -dc 0-9)
      if [ "$free" -lt 80 ]; then  # every pre-registered job is claimed before any new one, so their weights can go
        for o in Qwen--Qwen2.5-VL-7B-Instruct Boshenxx--Time-R1-7B OpenGVLab--VideoChat-R1_7B TencentARC--TimeLens-7B \
                 XiaomiMiMo--MiMo-VL-7B-RL Qwen--Qwen3-VL-8B-Instruct TencentARC--TimeLens-8B \
                 OpenGVLab--VideoChat-Flash-Qwen2-7B_res448 OpenGVLab--InternVL3_5-8B-HF llava-hf--llava-onevision-qwen2-7b-ov-hf; do
          rm -rf ~/.cache/huggingface/hub/models--$o
        done
        log "pruned pre-registered model weights (free was ${free}G)"
      fi
      dd=${d%@*}; lim=0; [ "$dd" != "$d" ] && lim=${d##*@}  # "<dataset>@N": first N queries only (smoke test)
      py=./.venv-new/bin/python; [ $style = molmo-native ] && py=./.venv-molmo/bin/python  # Molmo3 remote code
      $py $KIT/eval_new.py --style $style --model_path $m --dataset $dd --limit $lim \
        --pred_path $OUT/$tag/$d > $OUT/$tag/$d.0.log 2>&1
      cp $OUT/$tag/${d}_0.jsonl $dst 2>/dev/null
    elif [ $kind = harness ]; then
      # ActivityNet's long videos OOM-kill a 32 GB host with 4 DataLoader workers (Dec 4: Qwen2.5-VL and TimeLens-7B);
      # 2 workers only change memory and speed, not the inputs or the predictions
      MEMG=$(awk "/MemTotal/{print int(\$2/1048576)}" /proc/meminfo)  # ActivityNet decode: a worker can peak at ~16 GB on long videos; 2 workers on 32 GB, 3 on 64 GB (4 OOMed)
      # padded ActivityNet videos are about 3x longer: one worker on 32 GB (two OOMed on Dec 7), two on 64 GB
      case $d in activitynet-pad*) [ "$MEMG" -ge 60 ] && export TIMELENS_WORKERS=2 || export TIMELENS_WORKERS=1 ;;
                 activitynet-*) [ "$MEMG" -ge 60 ] && export TIMELENS_WORKERS=3 || export TIMELENS_WORKERS=2 ;; *) export TIMELENS_WORKERS=${TIMELENS_WORKERS_DEFAULT:-4} ;; esac
      CUDA_VISIBLE_DEVICES=$GPUS model_path=$m datasets=$d pred_path=$OUT/.h bash scripts/eval_timelens_bench.sh > $OUT/$tag/$d.log 2>&1
      f=$(ls -t $OUT/.h/${tag}_*/$d.jsonl 2>/dev/null | head -1); [ -n "$f" ] && cp $f $dst
    else
      py=python; [ $style = videochat-flash ] && py=./.venv-vcflash/bin/python   # remote code pins transformers 4.40.1
      for i in $(seq 0 $((N - 1))); do
        CUDA_VISIBLE_DEVICES=${G[$i]} $py $KIT/eval_adapter.py --style $style --model_path $m --dataset $d \
          --pred_path $OUT/$tag/$d --chunk $N --index $i --batch 1 > $OUT/$tag/$d.$i.log 2>&1 &
      done
      wait
      cat $OUT/$tag/${d}_*.jsonl > $dst 2>/dev/null
    fi
    log "done $tag $d: $(grep -c . $dst 2>/dev/null || echo 0) predictions"
    python $KIT/score_grounding.py $OUT > $OUT/summary.txt 2>&1 || true
    [ -n "$S3" ] && aws s3 sync $OUT $S3/v2/ --exclude ".h/*" --quiet
  done
done
log ALL_DONE
[ -n "$S3" ] && aws s3 sync $OUT $S3/v2/ --exclude ".h/*" --quiet
