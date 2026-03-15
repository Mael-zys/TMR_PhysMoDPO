#!/usr/bin/env bash
set -euo pipefail

if [[ "${CONDA_DEFAULT_ENV:-}" != "omnicontrol" ]]; then
  echo "[WARN] Expected conda env 'omnicontrol', current: '${CONDA_DEFAULT_ENV:-<none>}'" >&2
fi

RUN_DIR="${RUN_DIR:-outputs/tmr_h1_h1}"
CKPT="${CKPT:-last}"
DEVICE="${DEVICE:-cuda}"
PROTOCOL="${PROTOCOL:-all}"
BATCH_SIZE="${BATCH_SIZE:-256}"

# Optional overrides for evaluating with a different data root.
ANNOTATIONS_DIR="${ANNOTATIONS_DIR:-}"
MOTION_BASE_DIR="${MOTION_BASE_DIR:-}"
STATS_BASE_DIR="${STATS_BASE_DIR:-}"

EXTRA_ARGS=()
if [[ -n "${ANNOTATIONS_DIR}" ]]; then
  EXTRA_ARGS+=("annotations_dir=${ANNOTATIONS_DIR}")
fi
if [[ -n "${MOTION_BASE_DIR}" ]]; then
  EXTRA_ARGS+=("motion_base_dir=${MOTION_BASE_DIR}")
fi
if [[ -n "${STATS_BASE_DIR}" ]]; then
  EXTRA_ARGS+=("stats_base_dir=${STATS_BASE_DIR}")
fi

HYDRA_FULL_ERROR=1 python retrieval.py \
  run_dir="${RUN_DIR}" \
  "ckpt='${CKPT}'" \
  device="${DEVICE}" \
  protocol="${PROTOCOL}" \
  batch_size="${BATCH_SIZE}" \
  "${EXTRA_ARGS[@]}"
