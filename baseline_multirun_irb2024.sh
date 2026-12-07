#!/bin/bash
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem-per-cpu=8gb
#SBATCH --partition=hpg-turin
#SBATCH --gpus=1
#SBATCH --time=48:00:00
#SBATCH --output=%x.%j.out
#SBATCH --account=ruogu.fang
#SBATCH --qos=ruogu.fang

date;hostname;pwd

# Optional flag, accepted anywhere in the arguments: --fix_extractor freezes
# the VisionFM backbone (fixed feature extractor) and trains only the head.
FIX_EXTRACTOR_ARG=""
FIXEXT_TAG=""
_ARGS=()
for _A in "$@"; do
    if [ "$_A" = "--fix_extractor" ]; then
        FIX_EXTRACTOR_ARG="--fix_extractor"
        FIXEXT_TAG="-fixext"
    else
        _ARGS+=("$_A")
    fi
done
set -- "${_ARGS[@]}"

module load conda
conda activate vfm

SCRIPT=$1 #AMD_all_split 2, Cataract_all_split 2, DR_all_split 6, Glaucoma_all_split 6, DR_binary_all_split 2, Glaucoma_binary_all_split 2
MODEL="vit_base"
FINETUNED_MODEL="VisionFM_OCT"
LR=${2:-"1e-3"}
Num_CLASS=${3:-"2"}
weight_decay="0.05"
Eval_score="auc"
Modality=${4:-"OCT"} # CFP, OCT, OCT_CFP
SUBSETNUM=${5:-0} # 0, 500, 1000

NUM_K=0

echo $SLURM_JOBID

#sbatch baseline_multirun_irb2024.sh finetune_retfound_UFbenchmark_irb2024v5.sh 1e-3 2 OCT 0
#sbatch baseline_multirun_irb2024.sh finetune_retfound_UFbenchmark_irb2024v5.sh 1e-3 2 Fundus 0
#DATASETS=(AMD_all_split Cataract_all_split DR_all_split Glaucoma_all_split DR_binary_all_split Glaucoma_binary_all_split DR_filtered_all_split DR_fbinary_all_split Glaucoma_filtered_all_split Glaucoma_fbinary_all_split)  # List of datasets
#CLASSES=(2 2 6 6 2 2 5 2 4 2)  # Number of classes for each dataset
DATASETS=(DR_fbinary_all_split Glaucoma_fbinary_all_split)  # List of datasets
CLASSES=(2 2)  # Number of classes for each dataset
for i in "${!DATASETS[@]}"
do
    # Create a job name based on the variables
    DATASET="${DATASETS[$i]}"
    NUM_CLASS="${CLASSES[$i]}"
    echo "Running dataset: $DATASET with num_class=$NUM_CLASS"
    # Submit the job to Slurm
    echo "bash $SCRIPT $DATASET $LR $NUM_CLASS $Modality $SUBSETNUM ${FIX_EXTRACTOR_ARG}"
    bash $SCRIPT $DATASET $LR $NUM_CLASS $Modality $SUBSETNUM ${FIX_EXTRACTOR_ARG}
    sleep 1 # Optional: sleep to avoid overwhelming the scheduler
done