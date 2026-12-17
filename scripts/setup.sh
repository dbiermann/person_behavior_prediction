#!/usr/bin/env bash
# One-time setup inside the container: clones JAAD, DEIM and DEIMv2, creates the models/ layout
# and checks the GPU.
# The devcontainer runs it automatically; without VS Code run `bash scripts/setup.sh` once.
# Idempotent: safe to re-run.
set -euo pipefail

WORKSPACE="$(pwd)"
DATA_DIR="${DATA_DIR:-$WORKSPACE/data}"
MODELS_DIR="${MODELS_DIR:-$WORKSPACE/models}"

# The repo is bind-mounted from the host, so its owner differs from the container user.
git config --global --add safe.directory "$WORKSPACE"

# models/            this project's PyTorch Lightning code (tracked by git)
# models/DEIM:       DEIM source code (cloned below)
# models/pretrained: downloaded detector weights (yolo26s.pt, DEIM checkpoints)
mkdir -p "$DATA_DIR" "$MODELS_DIR/pretrained"

clone_if_missing() {
    local url="$1" dest="$2"
    if [ -d "$dest/.git" ]; then
        echo "✓ $dest already present"
    else
        git clone --depth 1 "$url" "$dest"
    fi
}

# JAAD goes into the data volume: its download script and jaad_data.py expect
# JAAD_clips/ and images/ inside the repo folder.
clone_if_missing https://github.com/ykotseruba/JAAD.git        "$DATA_DIR/JAAD"
clone_if_missing https://github.com/ShihuaHuang95/DEIM.git     "$MODELS_DIR/DEIM"
# DEIMv2 code builds the model; its weights come from the Hugging Face Hub (Intellindust/DEIMv2_*).
clone_if_missing https://github.com/Intellindust-AI-Lab/DEIMv2.git "$MODELS_DIR/DEIMv2"

python - <<'EOF'
import torch
print(f"torch {torch.__version__}, CUDA build {torch.version.cuda}")
if torch.cuda.is_available():
    for i in range(torch.cuda.device_count()):
        p = torch.cuda.get_device_properties(i)
        print(f"  GPU {i}: {p.name}, sm_{p.major}{p.minor}, {p.total_memory / 2**30:.0f} GB")
else:
    print("  No GPU visible in the container (CPU only).")
EOF
