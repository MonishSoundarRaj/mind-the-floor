#!/bin/bash
# Environments for the exploratory 2026-model extension (not part of the pre-registered pool). Run from the TimeLens
# root while other jobs run: it only installs into new venvs and never touches .venv or .venv-vcflash.
#   .venv-new    vLLM 0.34 (Qwen3.5 / 3.6 / 3.8 / 4, Gemma 4) with the transformers it pins
#   .venv-molmo  Molmo3 (remote code tested by Ai2 with transformers 5.5.3 and torch 2.11)
# Usage: bash setup_new.sh > ~/setup_new.log 2>&1
set -euo pipefail
export PATH="$HOME/.local/bin:$PATH"
cd ~/work/TimeLens
if ! .venv-new/bin/python -c "import vllm" 2>/dev/null; then
  [ -x .venv-new/bin/python ] || uv venv -q --python 3.12 .venv-new
  VIRTUAL_ENV=.venv-new uv pip install -q "vllm==0.34.0" av qwen-vl-utils "huggingface_hub[cli]"  # vllm pins transformers
fi
# torchvision 0.29 dropped io.read_video, so qwen-vl-utils needs decord (eva-decord bundles its own FFmpeg)
.venv-new/bin/python -c "import decord" 2>/dev/null || VIRTUAL_ENV=.venv-new uv pip install -q eva-decord
.venv-new/bin/python -c "import vllm, transformers, torch; print('new: vllm', vllm.__version__, 'transformers', transformers.__version__, 'torch', torch.__version__, 'cuda', torch.version.cuda)"
if ! .venv-molmo/bin/python -c "import transformers" 2>/dev/null; then
  [ -x .venv-molmo/bin/python ] || uv venv -q --python 3.12 .venv-molmo
  VIRTUAL_ENV=.venv-molmo uv pip install -q "torch==2.11.*" torchvision "transformers==5.5.3" numpy pillow av accelerate \
    "huggingface_hub[cli]"
fi
.venv-molmo/bin/python -c "import transformers, torch; print('molmo: transformers', transformers.__version__, 'torch', torch.__version__)"
echo SETUP_NEW_OK
