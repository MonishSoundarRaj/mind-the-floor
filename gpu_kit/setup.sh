#!/bin/bash
# One-time setup on the GPU machine (Linux, CUDA 12.x driver, >= 300 GB disk). Lessons from the 2026-12-02 RunPod pilot:
# Python 3.11 (via uv), the prebuilt flash-attn wheel, tar --no-same-owner, and a separate venv for VideoChat-Flash.
# Usage: bash setup.sh /path/to/work   (gpu_kit must sit next to this script). Then: cd work/TimeLens && run_v2.sh
set -e
WORK=${1:-$PWD/work}
KIT=$(cd "$(dirname "$0")" && pwd)
FA=https://github.com/Dao-AILab/flash-attention/releases/download/v2.7.4.post1
mkdir -p "$WORK" && cd "$WORK"
export PATH="$HOME/.local/bin:$PATH"  # Ubuntu 24.04+ refuses plain --user installs (PEP 668), hence the fallbacks
command -v uv >/dev/null || python3 -m pip install -q --user uv==0.11.8 || python3 -m pip install -q --user --break-system-packages uv==0.11.8 \
  || curl -LsSf https://astral.sh/uv/0.11.8/install.sh | sh

# 1. TimeLens harness (TimeLens-7B/8B, Qwen2.5-VL, Qwen3-VL) + eval_adapter.py styles except videochat-flash
[ -d TimeLens ] || git clone --depth 1 https://github.com/TencentARC/TimeLens.git
cd TimeLens
uv venv -q --python 3.11 .venv && source .venv/bin/activate
uv pip install -q -r requirements.txt --index-strategy unsafe-best-match --extra-index-url https://download.pytorch.org/whl/cu124
uv pip install -q "$FA/flash_attn-2.7.4.post1+cu12torch2.6cxx11abiFALSE-cp311-cp311-linux_x86_64.whl"
uv pip install -q "av<14" "huggingface_hub[cli]" awscli  # av<14: torchvision 0.21's reader breaks on av>=14
python -c "import torch, flash_attn; print('torch', torch.__version__, 'cuda', torch.cuda.is_available(), 'flash_attn', flash_attn.__version__)"
mkdir -p data/paired && cp "$KIT"/data/*.json data/paired/
python "$KIT"/patch_timelens.py

# 2. VideoChat-Flash: its remote code pins transformers 4.40.1, so it gets its own venv
uv venv -q --python 3.11 .venv-vcflash
VIRTUAL_ENV=.venv-vcflash uv pip install -q torch==2.4.0 torchvision==0.19.0 --index-url https://download.pytorch.org/whl/cu124
VIRTUAL_ENV=.venv-vcflash uv pip install -q transformers==4.40.1 av imageio decord opencv-python-headless timm einops \
  "$FA/flash_attn-2.7.4.post1+cu12torch2.4cxx11abiFALSE-cp311-cp311-linux_x86_64.whl"

# 3. Videos: TimeLens-Bench (74 GB: Charades 6.5, ActivityNet 50, QVHighlights 17.5), the same videos as the paired sets
hf download TencentARC/TimeLens-Bench --repo-type=dataset --local-dir data/TimeLens-Bench
mkdir -p data/TimeLens-Bench/videos
find data/TimeLens-Bench/video_shards -name "*.tar.gz" | xargs -P 4 -I {} tar --no-same-owner -xzf {} -C data/TimeLens-Bench/videos
rm -rf data/TimeLens-Bench/video_shards
for b in charades activitynet qvhighlights; do  # shard layout: link whatever folder holds each benchmark's mp4s
  [ -d data/TimeLens-Bench/videos/$b ] || echo "WARNING: data/TimeLens-Bench/videos/$b missing; check the shard layout"
  echo "$b: $(find -L data/TimeLens-Bench/videos/$b -name '*.mp4' 2>/dev/null | wc -l) mp4"
done
echo "setup done in $WORK/TimeLens"
