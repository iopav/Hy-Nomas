#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."

# Supply ordinary (non-FP8) PixelUMM weights; computation is explicitly FP16.
: "${DIT_WEIGHT:?Set DIT_WEIGHT to the INT8 DiT checkpoint}"
: "${VAE_WEIGHT:?Set VAE_WEIGHT to the non-FP8 PixelUMM checkpoint}"
export CUDA_VISIBLE_DEVICES="${SESSION_GPU:-0}"
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"

exec "${PYTHON:-python}" scripts/inference/run_single_gpu_session.py \
  --input "${SESSION_INPUT:-scripts/inference/examples/session_three_turns.json}" \
  --output "${SESSION_OUTPUT:-outputs/session_$(date +%Y%m%d_%H%M%S)}" \
  --mode "${SESSION_MODE:-compare}" \
  "dit_weight='$DIT_WEIGHT'" "model.vae.checkpoint='$VAE_WEIGHT'" "$@"
