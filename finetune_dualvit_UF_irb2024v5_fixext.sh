#!/bin/bash
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem-per-cpu=4gb
#SBATCH --partition=hpg-turin
#SBATCH --gpus=1
#SBATCH --time=48:00:00
#SBATCH --output=%x.%j.out
#SBATCH --account=ruogu.fang
#SBATCH --qos=ruogu.fang

date;hostname;pwd

# Dual (late-fusion: average of the OCT and Fundus head logits) evaluation of the LINEAR-PROBE VisionFM models.
# Counterpart of finetune_dualvit_UF_irb2024v5.sh, but:
#   * reads the checkpoints written by finetune_retfound_UFbenchmark_irb2024v5.sh --fix_extractor, i.e.
#       ./results/<STUDY>-IRB2024_v5-all-VisionFM_OCT-{OCT,Fundus}-bs128ep100lr1e-3optadamw-auceval-subtr<SUBSETNUM>-fixext/checkpoint_best_finetune.pth
#   * writes to  ./results/<STUDY>-IRB2024_v5-all-VisionFM_OCT-Dual-bs128ep100lr1e-3optadamw-auceval-subtr<SUBSETNUM>-fixext_test
#     (and uses the same string as wandb --task name), so the fine-tuned dual results are not overwritten
#   * calls inference_dualvisionfm_for_multiclass_classification_UF_fixext.py (the original script wraps the heads in
#     DistributedDataParallel without a process group and would crash / load a random head, see header of that file)
# Usage:
#   sbatch finetune_dualvit_UF_irb2024v5_fixext.sh AMD_all_split 1e-3 2 Dual 0

module purge
module load conda
conda activate ${VFM_CONDA_ENV:-vfm310}
# Go to home directory
#cd $HOME
STUDY=$1 #AMD_all_split 2, Cataract_all_split 2, DR_all_split 6, Glaucoma_all_split 6, DR_binary_all_split 2, Glaucoma_binary_all_split 2
MODEL="vit_base"
FINETUNED_MODEL="VisionFM_OCT"
LR=${2:-"1e-3"}
Num_CLASS=${3:-"2"}
weight_decay="0.05"
Eval_score="auc"
Modality=${4:-"Dual"}
SUBSETNUM=${5:-0} # 0, 500, 1000. Selects the linear-probe checkpoints (subtr<SUBSETNUM>-fixext)
FIXEXT_TAG="-fixext"

NUM_K=0
data_type="IRB2024_v5"
IMG_Path="/orange/ruogu.fang/tienyuchang/IRB2024_imgs_paired/"
Epochs=100
OPTIMIZER="adamw" # "adamw" or "sgd"
BATCH_SIZE=128

PY_SCRIPT=${DUAL_PY_SCRIPT:-inference_dualvisionfm_for_multiclass_classification_UF_fixext.py}
RESULTS_DIR=./results
RUN_TAG=${STUDY}-${data_type}-all-${FINETUNED_MODEL}
SUFFIX=bs${BATCH_SIZE}ep${Epochs}lr${LR}opt${OPTIMIZER}-${Eval_score}eval-subtr${SUBSETNUM}${FIXEXT_TAG}
OCT_CKPT=${RESULTS_DIR}/${RUN_TAG}-OCT-${SUFFIX}/checkpoint_best_finetune.pth
FUNDUS_CKPT=${RESULTS_DIR}/${RUN_TAG}-Fundus-${SUFFIX}/checkpoint_best_finetune.pth
OUT_NAME=${RUN_TAG}-${Modality}-${SUFFIX}_test

echo $Num_CLASS
for _CK in "$OCT_CKPT" "$FUNDUS_CKPT"; do
    if [ ! -f "$_CK" ]; then
        echo "ERROR: linear-probe checkpoint not found: $_CK" >&2
        exit 1
    fi
done

# Modify the path to your singularity container 
python $PY_SCRIPT --oct_pretrained_weights $OCT_CKPT --fundus_pretrained_weights $FUNDUS_CKPT --arch $MODEL --avgpool_patchtokens 0 --input_size 224 --output_dir ${RESULTS_DIR}/${OUT_NAME} --data_path /orange/ruogu.fang/tienyuchang/OCTRFF_Data/data/UF-cohort/${data_type}/split/tune5-eval5/${STUDY}.csv --task ${OUT_NAME} --modality $Modality --num_workers 8 --batch_size_per_gpu $BATCH_SIZE --num_labels $Num_CLASS --extra 10 --img_dir $IMG_Path --new_subset_num $SUBSETNUM
