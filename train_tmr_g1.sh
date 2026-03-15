#!/usr/bin/env bash
set -euo pipefail



# Expect debugging/training in the same conda env.
if [[ "${CONDA_DEFAULT_ENV:-}" != "omnicontrol" ]]; then
  echo "[WARN] Expected conda env 'omnicontrol', current: '${CONDA_DEFAULT_ENV:-<none>}'" >&2
fi

# Common training defaults (from configs/*.yaml)
MODEL="tmr"
DATA="g1"
MOTION_LOADER="${MOTION_LOADER:-g1}"
SEED=1234

BATCH_SIZE=32
NUM_WORKERS=8
MAX_EPOCHS=500
LR="1e-4"

# Data-path defaults (override via env vars in command line)
# Example:
# MOTION_BASE_DIR=datasets/motions/g1_feats_velocity STATS_BASE_DIR=stats/g1/g1_velocity bash train_tmr_g1.sh
ANNOTATIONS_DIR="${ANNOTATIONS_DIR:-datasets/annotations/g1}"
MOTION_BASE_DIR="${MOTION_BASE_DIR:-datasets/motions/g1_feats}"
STATS_BASE_DIR="${STATS_BASE_DIR:-stats/g1/g1}"

# Save/log/checkpoint naming defaults (can override)
RUN_DIR="${RUN_DIR:-outputs/tmr_g1_g1}"
LOGGER_NAME="logs"
LOGGER_BACKEND="tensorboard" # choose: csv | tensorboard
CKPT_FILENAME="latest-{epoch}"
CKPT_EVERY_N_EPOCHS="${CKPT_EVERY_N_EPOCHS:-30}"

HYDRA_FULL_ERROR=1 python train.py \
  model="${MODEL}" \
  data="${DATA}" \
  data/motion_loader="${MOTION_LOADER}" \
  seed="${SEED}" \
  dataloader.batch_size="${BATCH_SIZE}" \
  dataloader.num_workers="${NUM_WORKERS}" \
  model.lr="${LR}" \
  trainer.max_epochs="${MAX_EPOCHS}" \
  trainer.accelerator=gpu \
  trainer.devices=1 \
  trainer.log_every_n_steps=50 \
  trainer.check_val_every_n_epoch=1 \
  data.path="${ANNOTATIONS_DIR}" \
  data.text_to_token_emb.path="${ANNOTATIONS_DIR}" \
  data.text_to_sent_emb.path="${ANNOTATIONS_DIR}" \
  data.motion_loader.base_dir="${MOTION_BASE_DIR}" \
  data.motion_loader.normalizer.base_dir="${STATS_BASE_DIR}" \
  run_dir="${RUN_DIR}" \
  logger="${LOGGER_BACKEND}" \
  logger.name="${LOGGER_NAME}" \
  "trainer.callbacks.0.filename='${CKPT_FILENAME}'" \
  "trainer.callbacks.1.filename='${CKPT_FILENAME}'" \
  trainer.callbacks.1.every_n_epochs="${CKPT_EVERY_N_EPOCHS}"
