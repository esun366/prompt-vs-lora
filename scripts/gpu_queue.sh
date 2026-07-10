#!/bin/bash
# Serial GPU work queue: waits for LoRA training to finish, then runs every
# critic-independent GPU stage in sequence. Safe to re-run (all stages resume).
set -uo pipefail
cd "$(dirname "$0")/.."
source .venv/bin/activate
export HF_HOME="$(pwd)/data/hf_cache"

echo "[queue] waiting for train_lora to finish..."
while pgrep -f "train_lora.py" > /dev/null; do sleep 20; done
echo "[queue] training done; adapters:"
ls data/adapters/ 2>/dev/null

echo "[queue] === stage 1: LoRA heldout comparison + out-of-scope regression ==="
python scripts/run_comparison.py 2>&1 | grep -vE "Warning|Loading weights"

echo "[queue] === stage 2: behavioral evidence on baseline failures ==="
python scripts/collect_behavioral.py --failures-only 2>&1 | grep -vE "Warning|Loading weights"

echo "[queue] === stage 3: mechanistic evidence (residual-stream gradients) ==="
python scripts/collect_mechanistic.py 2>&1 | grep -vE "Warning|Loading weights"

echo "[queue] === stage 4: activation patching (capped pairs) ==="
python scripts/activation_patching.py --max-pairs 30 2>&1 | grep -vE "Warning|Loading weights"

echo "[queue] ALL_QUEUE_STAGES_DONE"
