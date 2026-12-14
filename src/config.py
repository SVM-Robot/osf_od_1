"""Paths and constants for the VNMKJ YOLO11 baseline.

Everything a run needs to find is here; command-line flags override the paths.  The
dataset itself (chips, the single ANN file, the leakage-free splits) is read-only and
lives under ``DATA_ROOT``; nothing is copied into the repo.
"""

from __future__ import annotations

from pathlib import Path

# --- dataset -----------------------------------------------------------------
DATA_ROOT = Path("/cluster/projects/nn8106k/svm/data/vnmkj")
IMAGE_DIR = DATA_ROOT / "image"                       # <id>.png, ids 1..4673
LABEL_FILE = DATA_ROOT / "label" / "label.txt"        # one line of ANN records
SPLITS_CSV = DATA_ROOT / "additional_ds_info" / "splits_grouped.csv"  # use this one
GROUPS_CSV = DATA_ROOT / "additional_ds_info" / "groups.csv"

# category_id 1..5 in label.txt -> YOLO class 0..4 (order fixed by the dataset)
CLASS_NAMES = ("bs", "lw", "os", "rc", "si")
NUM_CLASSES = len(CLASS_NAMES)
N_FOLDS = 5

# no-data fill = pixel >= MASK_THRESHOLD (the 255 fill + fringe) or pixel == 0 (the 0 band);
# both are fill, not backscatter (detailed_dataset_info.md: "mask 255/0 in every loss")
MASK_THRESHOLD = 250
# boxes this covered by the no-data fill carry no usable signal (the 426 "fully-masked" boxes)
DEFAULT_MAX_MASK_FRAC = 0.95

# --- runs --------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parents[1]
OUTPUT_ROOT = Path("/cluster/projects/nn8106k/svm/runs/osf_od_1")
DATASET_DIR = PROJECT_ROOT / "datasets"

# --- training ----------------------------------------------------------------
# chips are up to 2735x2459 with ~7 px oil boxes; keep as much resolution as the square
# letterbox allows (7 px -> ~4 px at 1536, ~3 px at 1024).  Ultralytics letterboxes.
DEFAULT_IMGSZ = 1536
