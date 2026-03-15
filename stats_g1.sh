#!/usr/bin/env bash
set -euo pipefail

if [[ "${CONDA_DEFAULT_ENV:-}" != "omnicontrol" ]]; then
  echo "[WARN] Expected conda env 'omnicontrol', current: '${CONDA_DEFAULT_ENV:-<none>}'" >&2
fi

DATA="g1"
MOTION_LOADER="${MOTION_LOADER:-g1}"

# Override via env vars when needed.
ANNOTATIONS_DIR="${ANNOTATIONS_DIR:-datasets/annotations/g1}"
MOTION_BASE_DIR="${MOTION_BASE_DIR:-datasets/motions/g1_feats}"
STATS_BASE_DIR="${STATS_BASE_DIR:-stats/g1/g1}"

HYDRA_FULL_ERROR=1 python -m prepare.motion_stats \
  data="${DATA}" \
  data/motion_loader="${MOTION_LOADER}" \
  data.path="${ANNOTATIONS_DIR}" \
  data.text_to_token_emb.path="${ANNOTATIONS_DIR}" \
  data.text_to_sent_emb.path="${ANNOTATIONS_DIR}" \
  data.motion_loader.base_dir="${MOTION_BASE_DIR}" \
  data.motion_loader.normalizer.base_dir="${STATS_BASE_DIR}"
