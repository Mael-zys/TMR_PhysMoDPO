

VERSION=guofeats
MOTION_LOADER=g1_guofeats
ANNOTATIONS_DIR=datasets/annotations/g1
MOTION_BASE_DIR=datasets/motions/g1_feats_${VERSION}
STATS_BASE_DIR=stats/g1/g1_${VERSION}
RUN_DIR=outputs/tmr_g1_${VERSION}
CKPT_EVERY_N_EPOCHS="${CKPT_EVERY_N_EPOCHS:-30}"

export CUDA_VISIBLE_DEVICES=0

python src/process_g1_data.py \
  --joints_process_mode ${VERSION} \
  --annotations_dir ${ANNOTATIONS_DIR} \
  --motion_output ${MOTION_BASE_DIR} \
  --split_output ${ANNOTATIONS_DIR}/splits


ANNOTATIONS_DIR=${ANNOTATIONS_DIR} \
MOTION_BASE_DIR=${MOTION_BASE_DIR} \
STATS_BASE_DIR=${STATS_BASE_DIR} \
MOTION_LOADER=${MOTION_LOADER} \
bash stats_g1.sh


ANNOTATIONS_DIR=${ANNOTATIONS_DIR} \
MOTION_BASE_DIR=${MOTION_BASE_DIR} \
STATS_BASE_DIR=${STATS_BASE_DIR} \
MOTION_LOADER=${MOTION_LOADER} \
RUN_DIR=${RUN_DIR} \
CKPT_EVERY_N_EPOCHS=${CKPT_EVERY_N_EPOCHS} \
bash train_tmr_g1.sh



# Extract checkpoint weights after training.
HYDRA_FULL_ERROR=1 python extract.py run_dir=${RUN_DIR} 'ckpt="last"'

RUN_DIR=${RUN_DIR} \
ANNOTATIONS_DIR=${ANNOTATIONS_DIR} \
MOTION_BASE_DIR=${MOTION_BASE_DIR} \
STATS_BASE_DIR=${STATS_BASE_DIR} \
PROTOCOL=normal \
bash eval_tmr_g1.sh
