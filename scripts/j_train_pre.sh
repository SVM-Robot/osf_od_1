#!/bin/bash
#SBATCH --job-name=osf_od1_fold_pre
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

# Pretrained ablation: exactly j_train.sh, only the initial weights differ (MODEL/TAG).
#
# Download yolo11n.pt once on a node with internet (compute nodes are offline):
#     cd /cluster/projects/nn8106k/svm/osf_od_1 && mkdir -p weights
#     python -c "from ultralytics import YOLO; YOLO('yolo11n.pt')"   # drops yolo11n.pt in cwd
#     mv yolo11n.pt weights/
#
#     sbatch scripts/j_train_pre.sh

set -euo pipefail
export MODEL=${MODEL:-weights/yolo11n.pt}
export TAG=${TAG:-i1536pre}
export IMGSZ=${IMGSZ:-1536}
exec bash /cluster/projects/nn8106k/svm/osf_od_1/scripts/j_train.sh
