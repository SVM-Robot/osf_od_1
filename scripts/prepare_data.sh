#!/bin/bash
#SBATCH --job-name=osf_od1_data
#SBATCH --account=NN8106K
#SBATCH --time=00:30:00
#SBATCH --partition=cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem-per-cpu=4G
#SBATCH --output=/cluster/home/svmaddon/scripts/logs/outs/%x-%j.out
#SBATCH --error=/cluster/home/svmaddon/scripts/logs/errs/%x-%j.err

# Step 1 for osf_od_1: turn splits_grouped.csv + label/label.txt into the dataset layout
# Ultralytics reads - per fold, symlinked chips + one label .txt per chip + a data.yaml.
# Symlinks keep it cheap, so it is safe to re-run; existing chips are left alone.
#
#   sbatch scripts/prepare_data.sh                  (Slurm, CPU, ~1 min)
#   bash   scripts/prepare_data.sh                  (the same, straight on a login node)
#   bash   scripts/prepare_data.sh --folds 0 --copy  (one fold, real copies)

set -euo pipefail

PROJECT=/cluster/projects/nn8106k/svm/osf_od_1
DATA=/cluster/projects/nn8106k/svm/data/vnmkj
VENV=/cluster/projects/nn8106k/svm/venv-lite

module --quiet reset 2>/dev/null || true
module load Python/3.12.3-GCCcore-13.3.0 2>/dev/null || true
source "$VENV/bin/activate"

cd "$PROJECT"
python -m src.prepare_dataset --data-root "$DATA" --out "$PROJECT/datasets/osf" "$@"
