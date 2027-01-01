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

module load conda
conda activate ${VFM_CONDA_ENV:-vfm}   # the env of the linear-probe runs; the per-task script activates it too

# Dual late-fusion evaluation of the linear-probe (--fix_extractor) VisionFM OCT + Fundus models, 17 tasks
# (main 6 + add 9 + systemic 2; no PD, no *_filtered / *_fbinary).
# Run it exactly like baseline_multirun_irb2024_dual_all.sh (the tasks run sequentially inside one job):
#sbatch baseline_multirun_irb2024_dual_all_fixext.sh finetune_dualvit_UF_irb2024v5_fixext.sh 1e-3 2 Dual 0
# Positional 3 (Num_CLASS) is accepted but ignored; the class count is set per task below.
# Optional 6th argument = group: all (default) | main | add | sys
# Tasks whose OCT or Fundus linear-probe checkpoint is missing are skipped with a warning.
# Submit it through the guard (skipped if a job named vfmdual_lp_all is queued/running; GUARD_MAX_* caps apply if you set them):
#python3 slurm_guard.py submit -- sbatch -J vfmdual_lp_all baseline_multirun_irb2024_dual_all_fixext.sh finetune_dualvit_UF_irb2024v5_fixext.sh 1e-3 2 Dual 0
#
# Finished / running tasks are skipped (./slurm_guard.py check, per task): a task whose job (vfmdual_lp_<task>) is
# queued/running, whose wandb run (project VisionFM, name <task>-IRB2024_v5-all-VisionFM_OCT-Dual-...-fixext_test,
# matched exactly) is running, or which finished on wandb with test_auc / test_roc_auc is not run again.
# Environment: DRY_RUN=1 (print only)  GUARD=0 (no checks)  GUARD_FORCE=1 (run anyway)  GUARD_WANDB=0
#   GUARD_PYTHON (python for the guard, default python3)  GUARD_WANDB_PYTHON (python with wandb)

SCRIPT=${1:-"finetune_dualvit_UF_irb2024v5_fixext.sh"}
LR=${2:-"1e-3"}
Num_CLASS=${3:-"2"}
Modality=${4:-"Dual"}
SUBSETNUM=${5:-0} # 0, 500, 1000
GROUP=${6:-"all"}
export DRY_RUN=${DRY_RUN:-0}
FINETUNED_MODEL="VisionFM_OCT"
data_type="IRB2024_v5"
Epochs=100
OPTIMIZER="adamw"
BATCH_SIZE=128
Eval_score="auc"

echo $SLURM_JOBID

MAIN_DATASETS=(AMD_all_split Cataract_all_split DR_all_split Glaucoma_all_split DR_binary_all_split Glaucoma_binary_all_split)
MAIN_CLASSES=(2 2 6 6 2 2)
ADD_DATASETS=(DME_all_split CSR_all_split Drusen_all_split ERM_all_split MH_all_split CRVO_CRAO_all_split PVD_all_split RNV_all_split DME_binary_all_split)
ADD_CLASSES=(5 2 2 2 2 2 2 2 2)
SYS_DATASETS=(Diabetes_all_split DKD_all_split)
SYS_CLASSES=(2 2)
case "$GROUP" in
    all)  DATASETS=("${MAIN_DATASETS[@]}" "${ADD_DATASETS[@]}" "${SYS_DATASETS[@]}"); CLASSES=("${MAIN_CLASSES[@]}" "${ADD_CLASSES[@]}" "${SYS_CLASSES[@]}") ;;
    main) DATASETS=("${MAIN_DATASETS[@]}"); CLASSES=("${MAIN_CLASSES[@]}") ;;
    add)  DATASETS=("${ADD_DATASETS[@]}");  CLASSES=("${ADD_CLASSES[@]}") ;;
    sys)  DATASETS=("${SYS_DATASETS[@]}");  CLASSES=("${SYS_CLASSES[@]}") ;;
    *) echo "ERROR: group must be all|main|add|sys (got '$GROUP')" >&2; exit 1 ;;
esac

# ---- skip guard (./slurm_guard.py; under sbatch $0 is a spool copy, so also look in the submit dir) -----------------
if [ -z "${GUARD_PY:-}" ]; then
    for _g in "$(dirname "$0")/slurm_guard.py" "${SLURM_SUBMIT_DIR:-.}/slurm_guard.py" ./slurm_guard.py; do
        if [ -f "$_g" ]; then GUARD_PY="$_g"; break; fi
    done
fi
guard() { "${GUARD_PYTHON:-python3}" "${GUARD_PY:-slurm_guard.py}" "$@"; }
export GUARD_RUN_ID="run$$-$(date +%s)"   # one id per launcher run: GUARD_MAX_SUBMIT and DRY_RUN totals count this run only
rx_escape() { printf '%s' "$1" | sed 's/[][\.*^$+?(){}|]/\\&/g'; }
N_RUN=0; N_FAIL=0; N_FIN=0; N_BUSY=0; N_NOCKPT=0; STOP=""
# wandb run name = --task ${OUT_NAME} of the per-task script, OUT_NAME=${RUN_TAG}-${Modality}-${SUFFIX}_test
WANDB_OK=1
if ! grep -qF 'OUT_NAME=${RUN_TAG}-${Modality}-${SUFFIX}_test' "$SCRIPT" 2>/dev/null || ! grep -qF -- '--task ${OUT_NAME}' "$SCRIPT" \
   || ! grep -qF 'SUFFIX=bs${BATCH_SIZE}ep${Epochs}lr${LR}opt${OPTIMIZER}-${Eval_score}eval-subtr${SUBSETNUM}${FIXEXT_TAG}' "$SCRIPT" \
   || ! grep -qF 'RUN_TAG=${STUDY}-${data_type}-all-${FINETUNED_MODEL}' "$SCRIPT"; then
    echo "WARNING: $SCRIPT does not have the expected OUT_NAME / --task template: wandb check disabled (SLURM job-name check only)"
    WANDB_OK=0
fi

for i in "${!DATASETS[@]}"
do
    DATASET="${DATASETS[$i]}"
    NUM_CLASS="${CLASSES[$i]}"
    SUFFIX=bs${BATCH_SIZE}ep${Epochs}lr${LR}opt${OPTIMIZER}-${Eval_score}eval-subtr${SUBSETNUM}-fixext
    MISSING=0
    for M in OCT Fundus; do
        CK=./results/${DATASET}-${data_type}-all-${FINETUNED_MODEL}-${M}-${SUFFIX}/checkpoint_best_finetune.pth
        if [ ! -f "$CK" ]; then echo "WARNING: missing $CK"; MISSING=1; fi
    done
    if [ "$MISSING" = "1" ]; then
        echo "WARNING: skipping $DATASET (linear-probe checkpoint missing)"
        N_NOCKPT=$((N_NOCKPT + 1))
        continue
    fi
    FILTER=()
    if [ "$WANDB_OK" = "1" ]; then
        RUN_NAME="${DATASET}-${data_type}-all-${FINETUNED_MODEL}-${Modality}-${SUFFIX}_test"
        FILTER=(--wandb-project VisionFM --wandb-metric test_auc --wandb-metric test_roc_auc --wandb-regex "^$(rx_escape "$RUN_NAME")\$")
    fi
    guard check --job-name "vfmdual_lp_${DATASET%_all_split}" "${FILTER[@]}"
    rc=$?
    case $rc in
        0)  ;;
        10) N_FIN=$((N_FIN + 1)); continue ;;
        11) N_BUSY=$((N_BUSY + 1)); continue ;;
        *)  STOP="guard error (exit $rc); fix it or set GUARD=0"; break ;;
    esac
    N_RUN=$((N_RUN + 1))
    echo "bash $SCRIPT $DATASET $LR $NUM_CLASS $Modality $SUBSETNUM"
    if [ "$DRY_RUN" != "1" ]; then
        if ! bash $SCRIPT $DATASET $LR $NUM_CLASS $Modality $SUBSETNUM; then
            echo "ERROR: $DATASET failed (see the traceback above)" >&2
            N_RUN=$((N_RUN - 1)); N_FAIL=$((N_FAIL + 1))
        fi
        sleep 1
    fi
done
VERB=ran; [ "$DRY_RUN" = "1" ] && VERB="would run"
MSG="SUMMARY: $VERB $N_RUN | skipped finished $N_FIN | skipped running/queued $N_BUSY | held by cap 0 | checkpoints missing $N_NOCKPT"
[ "$N_FAIL" -gt 0 ] && MSG="$MSG | failed $N_FAIL"
[ -n "$STOP" ] && MSG="$MSG | stopped early ($STOP)"
[ -n "$STOP" ] || [ "$N_NOCKPT" -gt 0 ] && MSG="$MSG | re-run this command later; finished and running tasks are skipped"
echo "$MSG"
[ "$N_FAIL" -eq 0 ] && [ -z "$STOP" ]   # a failed task makes the job FAILED in sacct
