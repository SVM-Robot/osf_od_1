#!/bin/bash
#SBATCH --job-name=osf_od1_eval
#SBATCH --account=NN8106K
#SBATCH --time=00-02:00:00
#SBATCH --partition=accel
#SBATCH --array=0-4
#SBATCH --nodes=1
#SBATCH --gpus-per-node=1
#SBATCH --mem-per-gpu=32G
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --output=/cluster/home/svmaddon/scripts/logs/outs/%x-%A_%a.out
#SBATCH --error=/cluster/home/svmaddon/scripts/logs/errs/%x-%A_%a.err

# Score an already trained TAG without retraining: one job per fold runs src.evaluate on that
# fold's val split twice - with all boxes and with the scene-wide (>70 %) boxes removed - and
# writes $RUNS/$TAG/fold_${K}_val/metrics.json. This is what `j_train.sh EVAL=1` does after a
# run, pointed at checkpoints that already exist.
#
#   sbatch scripts/j_eval.sh                                  # TAG=i1536
#   sbatch --export=ALL,TAG=i1536pre scripts/j_eval.sh
#
# Needs the step-1 tree (scripts/prepare_data.sh) and the accel venv.

set -euo pipefail

PROJECT=/cluster/projects/nn8106k/svm/osf_od_1
RUNS=/cluster/projects/nn8106k/svm/runs/osf_od_1
VENV=/cluster/projects/nn8106k/svm/venv-lite

TAG=${TAG:-i1536}
SPLIT=${SPLIT:-val}
IMGSZ=${IMGSZ:-1536}
DEVICE=${DEVICE:-0}

# module is a shell function that interactive shells get from /etc/bash.bashrc.local; a batch
# script does not source it, so it must be initialised here (a job submitted from a non-login
# shell otherwise dies on `module: command not found`).
source /opt/cray/pe/lmod/lmod/init/bash
module --quiet reset
module load NRIS/GPU
module load Python/3.12.3-GCCcore-13.3.0
module load PyTorch/2.10.0
source "$VENV/bin/activate"

cd "$PROJECT"

K=${SLURM_ARRAY_TASK_ID:?this is an array job - submit it with sbatch, not bash}
WEIGHTS=$RUNS/$TAG/fold_${K}/weights/best.pt
DATA_YAML=$PROJECT/datasets/osf/fold_${K}/osf_fold_${K}.yaml
[[ -f "$WEIGHTS" ]] || { echo "missing $WEIGHTS - train TAG=$TAG first" >&2; exit 1; }
[[ -f "$DATA_YAML" ]] || { echo "missing $DATA_YAML - run scripts/prepare_data.sh first" >&2; exit 1; }

python -m src.evaluate \
    --weights "$WEIGHTS" \
    --data "$DATA_YAML" \
    --split "$SPLIT" \
    --imgsz "$IMGSZ" \
    --device "$DEVICE" \
    --out "$RUNS/$TAG/fold_${K}_val/metrics.json"
