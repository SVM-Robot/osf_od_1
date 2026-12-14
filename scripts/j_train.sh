#!/bin/bash
#SBATCH --job-name=osf_od1_fold
#SBATCH --account=NN8106K
#SBATCH --time=00-12:00:00
#SBATCH --partition=accel
#SBATCH --array=0-4
#SBATCH --nodes=1
#SBATCH --gpus-per-node=1
#SBATCH --mem-per-gpu=64G
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --output=/cluster/home/svmaddon/scripts/logs/outs/%x-%A_%a.out
#SBATCH --error=/cluster/home/svmaddon/scripts/logs/errs/%x-%A_%a.err

# Official Ultralytics YOLO11, one GPU job per fold (osf_od_1): train on fold_$K and
# validate every epoch on that fold's leakage-free val split (the selection metric).
# The 5-fold protocol means there is no static test split; the val side is the held-out set.
# With EVAL=1 the trained checkpoint is scored once on val, with and without the scene-wide
# (big) boxes, writing metrics.json.
#
#   sbatch scripts/j_train.sh         # baseline: from scratch, imgsz 1536
#   sbatch scripts/j_train_pre.sh     # the same + COCO-pretrained weights
#
# Ablations differ only in TAG/MODEL/IMGSZ/EPOCHS..., which can also be set at submit time:
#   sbatch --export=ALL,TAG=i2048,IMGSZ=2048 scripts/j_train.sh
#
# Requires the dataset (scripts/prepare_data.sh).  Every ablation writes its own $RUNS/$TAG.

set -euo pipefail

# ---- config: environment overrides; edit the defaults here -------------------
PROJECT=/cluster/projects/nn8106k/svm/osf_od_1
RUNS=/cluster/projects/nn8106k/svm/runs/osf_od_1
VENV=/cluster/projects/nn8106k/svm/venv-lite
LOG_DIR=/cluster/home/svmaddon/scripts/logs

TAG=${TAG:-i1536}             # output root, one per ablation
MODEL=${MODEL:-yolo11n.yaml}  # 'yolo11n.yaml' = from scratch; a .pt path = pretrained
IMGSZ=${IMGSZ:-1536}
EPOCHS=${EPOCHS:-100}
PATIENCE=${PATIENCE:-20}
BATCH=${BATCH:-4}
WORKERS=${WORKERS:-4}         # 2 loaders x 4 = 8 = cpus-per-task
CACHE=${CACHE:-ram}           # ~20 GB of decoded 5 MP chips in RAM; needs >=64G host mem
                              # (overridden below by --mem-per-gpu). Use CACHE=0 if mem is tight.
AMP=${AMP:-0}                 # off on purpose: keeps ablations numerically identical

DEVICE=${DEVICE:-0}
EVAL=${EVAL:-0}               # 1 = score val once, all boxes and without the big boxes
# -----------------------------------------------------------------------------


module --quiet reset
module load NRIS/GPU
module load Python/3.12.3-GCCcore-13.3.0
module load PyTorch/2.10.0
source "$VENV/bin/activate"

cd "$PROJECT"
mkdir -p "$RUNS/$TAG" "$LOG_DIR/outs" "$LOG_DIR/errs"

K=${SLURM_ARRAY_TASK_ID:?this is an array job - submit it with sbatch, not bash}
DATA_YAML=$PROJECT/datasets/osf/fold_${K}/osf_fold_${K}.yaml
[[ -f "$DATA_YAML" ]] || { echo "missing $DATA_YAML - run scripts/prepare_data.sh first" >&2; exit 1; }

if [[ "$MODEL" == *.pt && ! -f "$MODEL" ]]; then
    [[ -f "$PROJECT/$MODEL" ]] || { echo "weights not found: '$MODEL' (and not '$PROJECT/$MODEL')" >&2; exit 1; }
    MODEL=$PROJECT/$MODEL
fi

TRAIN_ARGS=(
    train
    --data "$DATA_YAML"
    --weights "$MODEL"
    --imgsz "$IMGSZ"
    --epochs "$EPOCHS"
    --patience "$PATIENCE"
    --batch "$BATCH"
    --workers "$WORKERS"
    --cache "$CACHE"
    --device 0
    --project "$RUNS/$TAG"
    --name "fold_${K}"
)
[[ "$AMP" == "1" || "$AMP" == "True" ]] && TRAIN_ARGS+=(--amp)

# Augmentation is set in src/model.py: only horizontal flip is kept; mosaic/scale/rotate
# would shrink the ~7 px oil boxes below one feature stride.
python -m src.model "${TRAIN_ARGS[@]}"

# --- evaluation protocol ------------------------------------------------------
# Training already validates on the fold's val split every epoch (results.csv / results.png).
# EVAL=1 scores the best checkpoint once, reporting metrics with all boxes and with the
# scene-wide (>70 %) boxes removed - the shortcut the dataset warns about.
if [[ "$EVAL" == "1" ]]; then
    python -m src.evaluate \
        --weights "$RUNS/$TAG/fold_${K}/weights/best.pt" \
        --data "$DATA_YAML" \
        --split val \
        --imgsz "$IMGSZ" \
        --device "$DEVICE" \
        --out "$RUNS/$TAG/fold_${K}_val/metrics.json"
else
    echo "EVAL=0: val was not scored beyond the per-epoch curves."
    echo "  selection metric: $RUNS/$TAG/fold_${K}/results.csv (val split, every epoch)"
    echo "  to score it once:  sbatch --export=ALL,TAG=$TAG,EVAL=1 scripts/j_train.sh"
fi
