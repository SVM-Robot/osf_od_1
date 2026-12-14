"""Score a checkpoint, with and without the scene-wide ("big") boxes.

The dataset has 403 boxes covering >50 % of their chip (204 >70 %); as whole-scene labels
they act as a shortcut ("some dark texture somewhere").  ``stats.json``/``groups.csv``
recommend reporting metrics both ways.  This module builds a label set with the big boxes
removed (the images are shared) and runs Ultralytics' validator on both, writing one JSON.

Ultralytics is imported lazily, so the filtering helpers are usable - and testable - without
torch installed.

Usage::

    python -m src.evaluate --weights runs/osf_od_1/fold_0/weights/best.pt \\
        --data datasets/osf/fold_0/osf_fold_0.yaml --split val \\
        --out runs/osf_od_1/fold_0_val/metrics.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from . import config

#: a box covering more than this fraction of the chip is a scene-wide label
BIG_BOX_FRAC = 0.70


def is_big_box(cx: float, cy: float, w: float, h: float, frac: float = BIG_BOX_FRAC) -> bool:
    """True if the normalised box covers more than ``frac`` of the chip."""
    return w * h > frac


def filter_label_lines(lines: list[str], frac: float = BIG_BOX_FRAC) -> list[str]:
    """Drop ``cls cx cy w h`` lines whose area exceeds ``frac`` (keeps the rest verbatim)."""
    kept: list[str] = []
    for line in lines:
        parts = line.split()
        if len(parts) != 5:
            continue
        _, _, _, w, h = parts
        if float(w) * float(h) <= frac:
            kept.append(line.rstrip("\n"))
    return kept


def build_filtered_split(fold_dir: Path, split: str, frac: float = BIG_BOX_FRAC) -> Path:
    """Write a labels tree without the big boxes and return the yaml that reads it.

    The images are shared through a symlink; only ``labels/<split>`` is rewritten.

    ``val`` is an explicit image *list*, never ``images/<split>``: Ultralytics resolves every
    yaml path (``data/utils.py``: ``data[k] = str((path / data[k]).resolve())``), so pointing it
    at ``images/<split>`` behind the symlink collapses back to the fold's real ``images/`` - and
    ``img2label_paths`` then reads the fold's own unfiltered ``labels/<split>``, making the
    comparison a silent no-op.  A list file keeps each image path verbatim, so the filtered
    ``labels/`` next to it is the one that gets read.
    """
    eval_dir = fold_dir / f"_lte{int(round(frac * 100))}"
    (eval_dir / "labels" / split).mkdir(parents=True, exist_ok=True)
    images_link = eval_dir / "images"
    if not images_link.exists():
        images_link.symlink_to(fold_dir / "images", target_is_directory=True)

    dropped = 0
    listed: list[Path] = []
    for image in sorted((fold_dir / "images" / split).iterdir()):
        src = fold_dir / "labels" / split / f"{image.stem}.txt"
        lines = src.read_text().splitlines() if src.exists() else []
        kept = filter_label_lines(lines, frac)
        dropped += len(lines) - len(kept)
        (eval_dir / "labels" / split / src.name).write_text("".join(line + "\n" for line in kept))
        listed.append(images_link / split / image.name)

    list_path = eval_dir / f"{split}_images.txt"
    list_path.write_text("".join(f"{path}\n" for path in listed))

    train_dir = fold_dir.resolve() / "images" / "train"
    names = ", ".join(config.CLASS_NAMES)
    yaml_path = eval_dir / f"osf_filtered{int(round(frac * 100))}.yaml"
    yaml_path.write_text(
        f"path: {eval_dir.resolve()}\n"
        f"train: {train_dir if train_dir.exists() else list_path.resolve()}\n"
        f"val: {list_path.resolve()}\n"
        f"names: [{names}]\n"
        f"nc: {config.NUM_CLASSES}\n"
    )
    print(f"filtered {split}: dropped {dropped} box(es) over {frac:.2f} -> {yaml_path}")
    return yaml_path


def run_val(data: str | Path, weights: str, split: str, imgsz: int, **kwargs) -> dict:
    """One ``yolo val`` pass -> the metric record (imports Ultralytics here, not at module load)."""
    from .model import VAL_DEFAULTS, YOLO11Detector, metrics_record

    metrics = YOLO11Detector(str(weights)).val(
        data=str(data), split=split, imgsz=imgsz, **{**VAL_DEFAULTS, **kwargs}
    )
    return metrics_record(metrics, weights=str(weights), data=str(data), split=split, imgsz=imgsz)


def parse_args(argv=None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--weights", required=True)
    parser.add_argument("--data", required=True, help="the fold's osf_fold_K.yaml")
    parser.add_argument("--split", default="val", choices=("train", "val"))
    parser.add_argument("--imgsz", type=int, default=config.DEFAULT_IMGSZ)
    parser.add_argument("--frac", type=float, default=BIG_BOX_FRAC, help="big-box threshold")
    parser.add_argument("--out", type=Path, required=True, help="where to write both records")
    parser.add_argument("--device", default="0")
    return parser.parse_args(argv)


def main(argv=None) -> None:
    args = parse_args(argv)
    fold_dir = Path(args.data).resolve().parent

    full = run_val(args.data, args.weights, args.split, args.imgsz, device=args.device)
    filtered_yaml = build_filtered_split(fold_dir, args.split, args.frac)
    no_big = run_val(filtered_yaml, args.weights, args.split, args.imgsz, device=args.device)

    record = {"all_boxes": full, f"without_boxes_gt_{args.frac:g}": no_big}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(record, indent=2, sort_keys=True) + "\n")
    print(json.dumps(record, indent=2, sort_keys=True))
    print(f"metrics -> {args.out}")


if __name__ == "__main__":
    main()
