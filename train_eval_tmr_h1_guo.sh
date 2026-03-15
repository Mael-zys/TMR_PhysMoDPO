#!/usr/bin/env bash
set -euo pipefail

VERSION=guofeats
MOTION_LOADER=h1_guofeats

H1_JOBLIB_PATH="${H1_JOBLIB_PATH:-datasets/motion/h1/amass_phc_filtered_h1_gt_body_pos.joblib}"
SOURCE_ANNOTATIONS_DIR="${SOURCE_ANNOTATIONS_DIR:-datasets/annotations/humanml3d}"
ANNOTATIONS_DIR="${ANNOTATIONS_DIR:-datasets/annotations/h1}"
MOTION_BASE_DIR="${MOTION_BASE_DIR:-datasets/motions/h1_feats_${VERSION}}"
STATS_BASE_DIR="${STATS_BASE_DIR:-stats/h1/h1_${VERSION}}"
RUN_DIR="${RUN_DIR:-outputs/tmr_h1_${VERSION}}"
CKPT_EVERY_N_EPOCHS="${CKPT_EVERY_N_EPOCHS:-30}"

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"

python src/process_h1_data.py \
  --h1_joblib_path "${H1_JOBLIB_PATH}" \
  --source_annotations_dir "${SOURCE_ANNOTATIONS_DIR}" \
  --annotations_output "${ANNOTATIONS_DIR}" \
  --motion_output "${MOTION_BASE_DIR}" \
  --split_output "${ANNOTATIONS_DIR}/splits" \
  --joints_process_mode "${VERSION}"

ANNOTATIONS_DIR="${ANNOTATIONS_DIR}" \
MOTION_BASE_DIR="${MOTION_BASE_DIR}" \
STATS_BASE_DIR="${STATS_BASE_DIR}" \
MOTION_LOADER="${MOTION_LOADER}" \
bash stats_h1.sh

ANNOTATIONS_DIR="${ANNOTATIONS_DIR}" \
MOTION_BASE_DIR="${MOTION_BASE_DIR}" \
STATS_BASE_DIR="${STATS_BASE_DIR}" \
MOTION_LOADER="${MOTION_LOADER}" \
RUN_DIR="${RUN_DIR}" \
CKPT_EVERY_N_EPOCHS="${CKPT_EVERY_N_EPOCHS}" \
bash train_tmr_h1.sh

HYDRA_FULL_ERROR=1 python extract.py run_dir="${RUN_DIR}" "ckpt='last'"

RUN_DIR="${RUN_DIR}" \
ANNOTATIONS_DIR="${ANNOTATIONS_DIR}" \
MOTION_BASE_DIR="${MOTION_BASE_DIR}" \
STATS_BASE_DIR="${STATS_BASE_DIR}" \
PROTOCOL=normal \
bash eval_tmr_h1.sh
