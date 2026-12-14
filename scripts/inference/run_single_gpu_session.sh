#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."

# The Python entry point composes the session preset. Accept its path like
# inference_from_config.sh, but never silently substitute another preset.
mode="${SESSION_MODE:-off}"
if [[ -n "${DIT_WEIGHT:-}" && -n "${VAE_WEIGHT:-}" ]]; then
  mode="${SESSION_MODE:-compare}"  # legacy environment-only invocation
fi
case "${1:-}" in
  single_gpu_session|configs/experiment/single_gpu_session.yaml|./configs/experiment/single_gpu_session.yaml)
    mode="${SESSION_MODE:-off}"
    shift ;;
  *=*) ;;
  *.yaml)
    echo "Expected configs/experiment/single_gpu_session.yaml" >&2
    exit 2 ;;
esac

input="${SESSION_INPUT:-scripts/inference/examples/session_three_turns.json}"
output="${SESSION_OUTPUT:-outputs/session_$(date +%Y%m%d_%H%M%S)}"
dit="${DIT_WEIGHT:-}"
vae="${VAE_WEIGHT:-}"
args=()
for arg in "$@"; do
  case "$arg" in
    dit_weight=*) dit="${arg#*=}"; mode="${SESSION_MODE:-off}" ;;
    model.vae.checkpoint=*) vae="${arg#*=}"; mode="${SESSION_MODE:-off}" ;;
    inference.prompt=*) input="${arg#*=}" ;;
    inference.save_path=*) output="${arg#*=}" ;;
    -h|--help)
      echo "Usage: bash $0 configs/experiment/single_gpu_session.yaml dit_weight=... model.vae.checkpoint=... inference.prompt=... inference.save_path=..."
      echo "SESSION_MODE=off|timing|profile|timeline|compare"
      exec "${PYTHON:-python}" scripts/inference/run_single_gpu_session.py --help ;;
    *) args+=("$arg") ;;
  esac
done
: "${dit:?Supply dit_weight=/path/to/int8.safetensors}"
: "${vae:?Supply model.vae.checkpoint=/path/to/non_fp8.safetensors}"
: "${input:?Supply a nonempty inference.prompt}"
: "${output:?Supply a nonempty inference.save_path}"
export CUDA_VISIBLE_DEVICES="${SESSION_GPU:-${CUDA_VISIBLE_DEVICES:-0}}"
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"

exec "${PYTHON:-python}" scripts/inference/run_single_gpu_session.py \
  --input "$input" --output "$output" --mode "$mode" \
  "dit_weight='$dit'" "model.vae.checkpoint='$vae'" "${args[@]}"
