#!/bin/bash
# I3e: separate environment and weights for DiffuEraser (its pinned versions conflict with ours).
# Run from curr/: bash scripts/setup_diffueraser.sh
set -e
cd "$(dirname "$0")/.."
ROOT="$PWD"
[ -d third_party/DiffuEraser ] || git clone --depth 1 https://github.com/lixiaowen-xw/DiffuEraser.git third_party/DiffuEraser

[ -x .venv-diffueraser/bin/python ] || python3.12 -m venv .venv-diffueraser
.venv-diffueraser/bin/python -m pip install -q -r third_party/DiffuEraser/requirements.txt

W=third_party/DiffuEraser/weights
.venv/bin/python - "$W" <<'EOF'
import sys
from huggingface_hub import hf_hub_download, snapshot_download
w = sys.argv[1]
snapshot_download("lixiaowen/diffuEraser", local_dir=f"{w}/diffuEraser")
snapshot_download("stable-diffusion-v1-5/stable-diffusion-v1-5", local_dir=f"{w}/stable-diffusion-v1-5",
                  allow_patterns=["model_index.json", "feature_extractor/*", "scheduler/*", "tokenizer/*",
                                  "text_encoder/config.json", "text_encoder/model.safetensors",
                                  "safety_checker/config.json", "safety_checker/model.safetensors"])
snapshot_download("stabilityai/sd-vae-ft-mse", local_dir=f"{w}/sd-vae-ft-mse")
hf_hub_download("wangfuyun/PCM_Weights", "sd15/pcm_sd15_smallcfg_2step_converted.safetensors",
                local_dir=f"{w}/PCM_Weights")
EOF

mkdir -p "$W/propainter"
for f in ProPainter.pth raft-things.pth recurrent_flow_completion.pth; do
  ln -sf "$ROOT/weights/$f" "$W/propainter/$f"
done
echo "DiffuEraser ready"
