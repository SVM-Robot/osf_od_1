"""Materialise the leakage-free split into the Ultralytics dataset layout.

For every fold it writes::

    datasets/osf/fold_<k>/
        images/{train,val}/<id>.png     symlink to the chip under --data-root
        labels/{train,val}/<id>.txt     ``cls cx cy w h`` per box (clamped to [0, 1])
        osf_fold_<k>.yaml               path / train / val / names / nc

The split is the committed ``splits_grouped.csv`` (groups intact), so the val side is a
leakage-free held-out set; there is no static test split - that is the 5-fold protocol.
Chips keep their native size: Ultralytics letterboxes to ``imgsz`` itself.

A box that lies (almost) entirely on the no-data fill (``pixel >= 250`` or the ``0`` band)
carries no backscatter signal, so it is dropped (``--max-mask-frac``, default 0.95 -> the
426 fully-masked boxes).  Use ``--keep-masked`` to keep every box.

Usage::

    python -m src.prepare_dataset                          # all folds, config paths
    python -m src.prepare_dataset --folds 0                # one fold
    python -m src.prepare_dataset --keep-masked --copy     # every box, real copies
"""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path

import numpy as np
from PIL import Image

from . import config
from .dataset import (
    Box,
    fold_partition,
    mask_fraction,
    read_grouped_splits,
    read_labels,
)

SPLITS = ("train", "val")


def label_lines(
    boxes: list[Box], image: np.ndarray | None, max_mask_frac: float | None
) -> tuple[list[str], int]:
    """Boxes -> YOLO label lines; drops masked boxes and exact duplicates.

    Returns ``(lines, dropped)`` where ``dropped`` counts boxes removed for sitting on the
    fill.  Exact duplicate rows are written once: Ultralytics de-duplicates while reading,
    so writing them only makes the files disagree with the instance counts ``yolo val``
    reports.
    """
    lines: list[str] = []
    seen: set[str] = set()
    dropped = 0
    for box in boxes:
        if image is not None and max_mask_frac is not None:
            if mask_fraction(image, box, config.MASK_THRESHOLD) > max_mask_frac:
                dropped += 1
                continue
        row = box.as_yolo()
        if row not in seen:
            seen.add(row)
            lines.append(row + "\n")
    return lines, dropped


def convert_fold(
    fold: int,
    sample_to_fold: dict[int, int],
    image_dir: Path,
    labels: dict[int, list[Box]],
    out_dir: Path,
    max_mask_frac: float | None = config.DEFAULT_MAX_MASK_FRAC,
    copy: bool = False,
) -> dict:
    """Write one fold's trees; returns ``{split: {"images", "boxes", "masked_dropped"}}``."""
    fold_dir = out_dir / f"fold_{fold}"
    for split in SPLITS:
        (fold_dir / "images" / split).mkdir(parents=True, exist_ok=True)
        (fold_dir / "labels" / split).mkdir(parents=True, exist_ok=True)

    train_ids, val_ids = fold_partition(sample_to_fold, fold)
    counts = {split: {"images": 0, "boxes": 0, "masked_dropped": 0} for split in SPLITS}

    for split, ids in (("train", train_ids), ("val", val_ids)):
        for sid in ids:
            source = image_dir / f"{sid}.png"
            if not source.exists():
                raise FileNotFoundError(f"chip missing: {source} - is --data-root right?")
            with Image.open(source) as image:
                array = None if max_mask_frac is None else np.asarray(image)

            lines, dropped = label_lines(labels.get(sid, []), array, max_mask_frac)
            (fold_dir / "labels" / split / f"{sid}.txt").write_text("".join(lines))

            target = fold_dir / "images" / split / f"{sid}.png"
            if not target.exists():
                if copy:
                    shutil.copy2(source, target)
                else:
                    target.symlink_to(source)

            counts[split]["images"] += 1
            counts[split]["boxes"] += len(lines)
            counts[split]["masked_dropped"] += dropped
    return counts


def write_yaml(path: Path, fold_dir: Path) -> None:
    """The ``data.yaml`` for one fold (absolute ``path``, so it works from any cwd)."""
    names = ", ".join(config.CLASS_NAMES)
    path.write_text(
        f"path: {fold_dir.resolve()}\n"
        "train: images/train\n"
        "val: images/val\n"
        f"names: [{names}]\n"
        f"nc: {config.NUM_CLASSES}\n"
    )


def check_fold(fold_dir: Path) -> None:
    """Fail loudly if the two trees do not mirror each other - YOLO swaps ``images``/``labels``."""
    for split in SPLITS:
        images = sorted(p.stem for p in (fold_dir / "images" / split).glob("*.png"))
        labels = sorted(p.stem for p in (fold_dir / "labels" / split).glob("*.txt"))
        if images != labels:
            missing = sorted(set(images) - set(labels))
            raise RuntimeError(f"{split}: {len(missing)} image(s) without a label, e.g. {missing[:1]}")


def parse_args(argv=None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--data-root", type=Path, default=config.DATA_ROOT)
    parser.add_argument("--splits", type=Path, default=config.SPLITS_CSV)
    parser.add_argument("--out", type=Path, default=config.DATASET_DIR / "osf")
    parser.add_argument("--folds", type=int, nargs="*", default=None, help="fold indices; default all")
    parser.add_argument(
        "--max-mask-frac",
        type=float,
        default=config.DEFAULT_MAX_MASK_FRAC,
        help="drop a box whose land/no-data coverage exceeds this (default 0.95)",
    )
    parser.add_argument("--keep-masked", action="store_true", help="keep every box, masked or not")
    parser.add_argument("--copy", action="store_true", help="copy chips instead of symlinking")
    return parser.parse_args(argv)


def main(argv=None) -> None:
    args = parse_args(argv)
    image_dir = args.data_root / "image"
    label_file = args.data_root / "label" / "label.txt"

    labels = read_labels(label_file, config.NUM_CLASSES)
    sample_to_fold = read_grouped_splits(args.splits)
    folds = args.folds if args.folds is not None else sorted(set(sample_to_fold.values()))
    max_mask_frac = None if args.keep_masked else args.max_mask_frac

    for fold in folds:
        counts = convert_fold(
            fold, sample_to_fold, image_dir, labels, args.out, max_mask_frac, copy=args.copy
        )
        fold_dir = args.out / f"fold_{fold}"
        write_yaml(fold_dir / f"osf_fold_{fold}.yaml", fold_dir)
        check_fold(fold_dir)
        summary = "  ".join(
            f"{s}={counts[s]['images']}img/{counts[s]['boxes']}box"
            f"/{counts[s]['masked_dropped']}dropped"
            for s in SPLITS
        )
        print(f"fold {fold}: {summary}")


if __name__ == "__main__":
    main()
