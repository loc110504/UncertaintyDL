#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT_DIR"

PYTHON_BIN="${PYTHON_BIN:-python3}"
VENV_DIR="${VENV_DIR:-.venv}"
DEVICE_ARG="${DEVICE_ARG:-}"
PRECOMPUTE_MAX_IMAGES="${PRECOMPUTE_MAX_IMAGES:-}"
VIS_NUM_SAMPLES="${VIS_NUM_SAMPLES:-8}"
EVAL_SPLIT="${EVAL_SPLIT:-test}"
RUN_SCOPE="${RUN_SCOPE:-mobilenet}"

MOBILENET_CONFIGS=(
  "configs/mobilenetv3_ce.yaml"
  "configs/mobilenetv3_edl.yaml"
  "configs/mobilenetv3_sam_edl.yaml"
)

ALL_CONFIGS=(
  "configs/resnet50_ce.yaml"
  "configs/resnet50_edl.yaml"
  "configs/resnet50_sam_edl.yaml"
  "configs/mobilenetv3_ce.yaml"
  "configs/mobilenetv3_edl.yaml"
  "configs/mobilenetv3_sam_edl.yaml"
)

resolve_configs() {
  case "$RUN_SCOPE" in
    mobilenet)
      printf '%s\n' "${MOBILENET_CONFIGS[@]}"
      ;;
    full)
      printf '%s\n' "${ALL_CONFIGS[@]}"
      ;;
    *)
      echo "Unsupported RUN_SCOPE=$RUN_SCOPE. Use mobilenet or full." >&2
      exit 1
      ;;
  esac
}

device_flags() {
  if [[ -n "$DEVICE_ARG" ]]; then
    printf -- "--device %s" "$DEVICE_ARG"
  fi
}

ensure_venv() {
  if [[ ! -d "$VENV_DIR" ]]; then
    echo "[setup] creating venv at $VENV_DIR"
    "$PYTHON_BIN" -m venv "$VENV_DIR"
  fi

  # shellcheck disable=SC1090
  source "$VENV_DIR/bin/activate"
}

setup_env() {
  ensure_venv
  echo "[setup] upgrading pip"
  "$PYTHON_BIN" -m pip install --upgrade pip
  echo "[setup] installing requirements"
  "$PYTHON_BIN" -m pip install -r requirements.txt
}

smoke_test() {
  ensure_venv
  echo "[smoke] mobilenetv3_ce"
  "$PYTHON_BIN" scripts/train.py --config configs/mobilenetv3_ce.yaml --debug $(device_flags)
}

precompute_sam() {
  ensure_venv
  local max_images_arg=()
  if [[ -n "$PRECOMPUTE_MAX_IMAGES" ]]; then
    max_images_arg=(--max-images "$PRECOMPUTE_MAX_IMAGES")
  fi

  echo "[sam] precomputing trainval masks"
  "$PYTHON_BIN" scripts/precompute_sam_masks.py \
    --config configs/mobilenetv3_sam_edl.yaml \
    --split trainval \
    "${max_images_arg[@]}" \
    $(device_flags)

  echo "[sam] precomputing test masks"
  "$PYTHON_BIN" scripts/precompute_sam_masks.py \
    --config configs/mobilenetv3_sam_edl.yaml \
    --split test \
    "${max_images_arg[@]}" \
    $(device_flags)
}

train_all() {
  ensure_venv
  mapfile -t configs < <(resolve_configs)
  for config in "${configs[@]}"; do
    echo "[train] $config"
    "$PYTHON_BIN" scripts/train.py --config "$config" $(device_flags)
  done
}

evaluate_all() {
  ensure_venv
  local config
  local run_name
  local checkpoint

  mapfile -t configs < <(resolve_configs)
  for config in "${configs[@]}"; do
    run_name="$("$PYTHON_BIN" - <<PY
from pathlib import Path
import yaml
cfg = yaml.safe_load(Path("$config").read_text())
print(cfg["run_name"])
PY
)"
    checkpoint="outputs/checkpoints/${run_name}/best_error_auroc.pt"
    if [[ ! -f "$checkpoint" ]]; then
      echo "[eval] missing $checkpoint, fallback to best_acc.pt"
      checkpoint="outputs/checkpoints/${run_name}/best_acc.pt"
    fi

    echo "[eval] $run_name with $checkpoint"
    "$PYTHON_BIN" scripts/evaluate.py \
      --config "$config" \
      --checkpoint "$checkpoint" \
      --split "$EVAL_SPLIT" \
      $(device_flags)
  done

  echo "[eval] summary saved to outputs/runs/summary.csv"
}

visualize_examples() {
  ensure_venv
  local checkpoint="outputs/checkpoints/mobilenetv3_sam_edl/best_error_auroc.pt"
  if [[ ! -f "$checkpoint" ]]; then
    checkpoint="outputs/checkpoints/mobilenetv3_sam_edl/best_acc.pt"
  fi

  echo "[viz] mobilenetv3_sam_edl"
  "$PYTHON_BIN" scripts/visualize_samples.py \
    --config configs/mobilenetv3_sam_edl.yaml \
    --checkpoint "$checkpoint" \
    --split "$EVAL_SPLIT" \
    --num-samples "$VIS_NUM_SAMPLES" \
    $(device_flags)
}

show_help() {
  cat <<'EOF'
Usage:
  bash run_full_method.sh [stage]

Stages:
  setup        Create venv and install requirements
  smoke        Run short CE smoke tests
  precompute   Precompute SAM masks for trainval and test
  train        Train all 6 configs
  eval         Evaluate all 6 configs and update outputs/runs/summary.csv
  visualize    Save SAM/CAM overlays for resnet50_sam_edl
  all          Run setup -> precompute -> train -> eval -> visualize
  help         Show this message

Optional env vars:
  PYTHON_BIN=python3
  VENV_DIR=.venv
  DEVICE_ARG=cuda
  PRECOMPUTE_MAX_IMAGES=20
  VIS_NUM_SAMPLES=8
  EVAL_SPLIT=test
  RUN_SCOPE=mobilenet

Examples:
  bash run_full_method.sh setup
  PRECOMPUTE_MAX_IMAGES=20 DEVICE_ARG=cuda bash run_full_method.sh precompute
  DEVICE_ARG=cuda bash run_full_method.sh all
  RUN_SCOPE=full DEVICE_ARG=cuda bash run_full_method.sh all
EOF
}

main() {
  local stage="${1:-help}"

  case "$stage" in
    setup)
      setup_env
      ;;
    smoke)
      smoke_test
      ;;
    precompute)
      precompute_sam
      ;;
    train)
      train_all
      ;;
    eval)
      evaluate_all
      ;;
    visualize)
      visualize_examples
      ;;
    all)
      setup_env
      precompute_sam
      train_all
      evaluate_all
      visualize_examples
      ;;
    help|-h|--help)
      show_help
      ;;
    *)
      echo "Unknown stage: $stage" >&2
      show_help
      exit 1
      ;;
  esac
}

main "${1:-help}"
