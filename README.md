# osf_od_1 — YOLO11 detection baseline on the VNMKJ fine-grained look-alike SAR set

Clean, self-contained baseline for **5-class object detection** on the VNMKJ dark-object SAR
chips (`0 bs · 1 lw · 2 os · 3 rc · 4 si`) using the **official Ultralytics YOLO11**. There is no
local detector, loss, trainer or metric code: everything that calls Ultralytics lives in
`src/model.py`, and the Slurm scripts only set knobs and invoke `python -m src.<...>`.

Dataset: `/cluster/projects/nn8106k/svm/data/vnmkj` — 4 673 grayscale chips (up to 2 735 × 2 459),
24 940 boxes, one label file `label/label.txt`. Splits and quirks: `additional_ds_info/` (see
`detailed_dataset_info.md`; `meta.xlsx` is deliberately unused). Read the code against
`src/config.py` and `src/dataset.py` for the shape of the data.

## Layout

```
src/config.py          paths + class names + defaults (the one place to point at data/output)
src/dataset.py         ANN parser, grouped-split reader, mask helper
src/prepare_dataset.py splits_grouped.csv + label.txt -> Ultralytics trees + data.yaml
src/model.py           the YOLO11 wrapper + `train`/`val`/`predict` CLI
src/evaluate.py        score a checkpoint with and without the scene-wide (big) boxes
src/visualize.py       draw GT (green) vs predicted (red) boxes
tests/                 parser, conversion, mask-drop and big-box-filter invariants
scripts/prepare_data.sh Step 1: build datasets/osf (Slurm CPU wrapper)
scripts/j_train.sh      Step 2: train + evaluate one YOLO11 per fold (Slurm accel array)
scripts/j_train_pre.sh  Step 2, COCO-pretrained ablation
scripts/j_eval.sh       Step 3: score an existing TAG on val (no retraining)
notebooks/inspect_predictions.ipynb  random-sample GT vs prediction grid (paths at the top)
README.md, requirements.txt, .gitignore
datasets/, runs/, weights/   generated / downloaded (git-ignored)
```

## 1. What to change before running

| where | what |
| --- | --- |
| `src/config.py` | `DATA_ROOT` (dataset root) and `OUTPUT_ROOT` (where runs are written) |
| `scripts/*.sh` | the same paths again, plus the Slurm `#SBATCH` header and hyperparameters |

Command-line flags override the config defaults (`--data-root`, `--out`, `--splits`).

## 2. Install

On the NRIS cluster the prepared environment is `/cluster/projects/nn8106k/svm/venv-lite`
(aarch64, `ultralytics` installed, runs on the `accel` partition):

```bash
pip install -r requirements.txt      # adds ultralytics>=8.3 into the venv
```

`pytest` + `pillow` alone (no torch) are enough to run `tests/` — e.g. in the x86
`venv-notebook`, where `PYTHONPATH=. pytest tests/` works on a login node.

## 3. Dataset handling — the quirks that matter

The dataset README (`detailed_dataset_info.md`) and `stats.json` drive every choice here.

* **One label file.** `label/label.txt` is a single line of
  `id:…,image_id:…,category_id:1..5,bbox:x,y,w,h` records; the bbox is normalised, `x,y` is the
  top-left corner (COCO: `x+w <= 1`, `y+h <= 1` for all 24 940 boxes). `src.dataset` parses it into
  centre form (`cx = x + w/2, cy = y + h/2`) and stores the class 0-indexed.
* **Leakage-free grouped splits.** `splits_grouped.csv` keeps similar scenes (`group_id`) intact,
  so the val side of a fold shares no scene with its train side. That is the protocol: **5-fold
  CV, no static test set** — the val split is the held-out set, aggregated over the five folds.
  (`splits_random.csv` is the leaky control; `splits_nested.csv` seals a test set if you want one.)
* **Land / no-data fill.** No-data is `pixel >= 250` (the 255 fill) **or** `0` (the 0 band present in
  nearly every chip), not backscatter. A box lying (>95 %) on that fill carries no signal;
  `prepare_dataset` drops the 1 such box and reports how many per split (`--max-mask-frac`,
  `--keep-masked` to keep all). See §6 for what is and is not masked in the loss.
* **Scale imbalance.** `os` is 43 % of boxes but ~38 px median area and ~7 px minimum; `bs`/`si`/`rc`
  carry huge scene-wide boxes. A small `imgsz` destroys oil, so the default is **imgsz 1536**
  (7 px → ~4 px). Ultralytics letterboxes, so no box is rescaled by hand.
* **Scene-wide boxes.** 204 boxes cover >70 % of their chip and act as a shortcut; `src.evaluate`
  reports metrics **with and without** them, as the dataset asks.

## 4. Step 1 — build the YOLO dataset (once, CPU, ~1 min)

```bash
cd /cluster/projects/nn8106k/svm/osf_od_1
sbatch scripts/prepare_data.sh          # or: bash scripts/prepare_data.sh
```

Per fold this writes (`src/prepare_dataset.py`):

```
datasets/osf/fold_<k>/
  images/{train,val}/<id>.png     symlink into $DATA (use --copy for real copies)
  labels/{train,val}/<id>.txt     one line per box: `cls cx cy w h`, normalised to [0, 1]
  osf_fold_<k>.yaml               path / train / val / names / nc
```

Chips are neither resized nor rewritten; Ultralytics letterboxes to `imgsz` itself. The label
files mirror the image tree because Ultralytics resolves a label by swapping `/images/` for
`/labels/` and the extension; the script refuses to finish if they differ.

## 5. Step 2 — train and evaluate (GPU, one job per fold)

```bash
sbatch scripts/j_train.sh        # baseline: from scratch, imgsz 1536
sbatch scripts/j_train_pre.sh    # the same + COCO-pretrained weights
```

Both run array `0-4`: each job trains on `fold_$K` and validates every epoch on that fold's
**val** split — the selection metric (`$RUNS/$TAG/fold_$K/results.csv`, `results.png`). Set
`EVAL=1` to score the best checkpoint once on val with and without the big boxes:

```
$RUNS = /cluster/projects/nn8106k/svm/runs/osf_od_1
  <TAG>/fold_$K/weights/best.pt   the checkpoint (best fitness = 0.1*mAP50 + 0.9*mAP50-95)
  <TAG>/fold_$K/results.csv/.png  per-epoch curves + PR / F1 / P / R / confusion plots
  <TAG>/fold_${K}_val/metrics.json  both metric records (written only with EVAL=1)
```

| knob | default | why |
| --- | --- | --- |
| `IMGSZ` | 1536 | keeps ~7 px oil at ~4 px; larger costs memory but never drops a chip |
| `EPOCHS` / `PATIENCE` | 100 / 20 | early stop the overfitting tail |
| `BATCH` | 4 | wide chips at imgsz 1536 are memory-heavy |
| `CACHE` | `ram` | decode each chip once instead of every epoch |
| `WORKERS` | 4 | 2 loaders × 4 = 8 = `--cpus-per-task` |
| `AMP` | `0` | keeps ablations numerically identical |
| augmentation | fliplr only | mosaic/scale/rotate would shrink the tiny oil boxes |

Local equivalent (any machine with `ultralytics`):

```bash
python -m src.model train --data datasets/osf/fold_0/osf_fold_0.yaml \
    --weights yolo11n.yaml --imgsz 1536 --epochs 100 --patience 20 --batch 4 \
    --device 0 --cache ram --project runs/osf_od_1 --name fold_0
python -m src.evaluate --weights runs/osf_od_1/fold_0/weights/best.pt \
    --data datasets/osf/fold_0/osf_fold_0.yaml --split val \
    --out runs/osf_od_1/fold_0_val/metrics.json
```

## 6. Metrics

`src.model val` records `metrics/mAP50(B)`, `metrics/mAP50-95(B)` and precision/recall at the
max-F1 confidence (`test`/`val` JSON via `metrics_record`). `src.evaluate` runs the same validator
twice and writes `{"all_boxes": …, "without_boxes_gt_0.7": …}` so the scene-label shortcut is
visible. `sbatch scripts/j_eval.sh` runs exactly that on an already trained `TAG` (folds 0-4, no
retraining) and leaves `<TAG>/fold_<k>_val/metrics.json` per fold; `j_train.sh EVAL=1` is the same
scoring appended to a run. Ultralytics decodes with its own class-aware NMS at
`conf=0.001, iou=0.7, max_det=300` (recorded with every score); the 928 cross-class overlaps need
the class-aware part.

### What is (and is not) masked in the loss

There is **no per-pixel masking** in this baseline. Ultralytics' YOLO detection loss is computed on
boxes, not on pixels, and offers no mask hook — so the `>=250` fill and `0` band are still fed to
the network as intensity (Ultralytics letterbox padding, a grey `114`, is separate and added
outside the chip). What the pipeline *does* do with the mask is **metadata-level**: `prepare_dataset`
measures each box's coverage by the no-data fill (`pixel >= 250` or `0`) and drops boxes that lie
(>95 %) on it, so the 1 signal-less box never enters training or the metrics.

Closing the gap for real requires one of:

* **Fill replacement at prepare time** (recommended, cheap): overwrite no-data pixels with plausible
  water values (e.g. the per-chip median of the valid pixels) while writing real copies
  (`--copy`), so the network never sees the artificial bright/dark regions. Changes pixels only,
  leaves boxes untouched.
* **Ignore the 29 >97 %-masked chips** — near-zero information; drop or down-weight them.
* A **custom Ultralytics loss/trainer** with a per-pixel weight from the mask (the only way to keep
  the `255/0` pixels out of the gradient without altering the chips).

## 7. Inspecting predictions

```bash
python -m src.visualize --data datasets/osf/fold_0/osf_fold_0.yaml --split val \
    --weights runs/osf_od_1/fold_0/weights/best.pt --limit 12 \
    --out runs/osf_od_1/fold_0_val/overlays
```

Ground truth is green, predictions red; omit `--weights` for ground truth only.

`notebooks/inspect_predictions.ipynb` is the same idea interactively: a seeded random sample of
one fold's val chips with GT (lime, dashed) and predictions (one colour per class, with the
score). Its first cell holds `DATA_ROOT` / `RUNS` / `TAG` / `FOLD` plus a `WEIGHTS` override, so a
lone `best.pt` downloaded next to a copy of `data/vnmkj` is enough — the raw chips, not the step-1
tree (whose `images/` are symlinks). The last cell scores the drawn chips with `yolo val`.

## 8. Pretrained weights

`scripts/j_train_pre.sh` is the pretrained ablation: identical to `j_train.sh`, only `MODEL`
differs. Download the weights **once on a node with internet** (compute nodes are offline):

```bash
cd /cluster/projects/nn8106k/svm/osf_od_1 && mkdir -p weights
python -c "from ultralytics import YOLO; YOLO('yolo11n.pt')"    # drops yolo11n.pt in the cwd
mv yolo11n.pt weights/
```

The chips are grayscale PNGs and Ultralytics reads them as 3-channel BGR by replication, so
3-channel COCO weights apply without touching the dataset.
