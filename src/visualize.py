"""Draw ground truth (green) and predicted (red) boxes on VNMKJ chips.

A plain script instead of a notebook, so it runs the same on a login node or as part of a
job.  Ground-truth overlays need only Pillow; predictions need Ultralytics, which is
imported lazily and only when ``--weights`` is given.

    python -m src.visualize --data datasets/osf/fold_0/osf_fold_0.yaml --split val \\
        --weights runs/osf_od_1/fold_0/weights/best.pt --limit 12 \\
        --out runs/osf_od_1/fold_0_val/overlays
"""

from __future__ import annotations

import argparse
from pathlib import Path

from PIL import Image, ImageDraw

from . import config
from .dataset import read_labels

#: one colour per class, indexed like ``config.CLASS_NAMES``
CLASS_COLORS = ((255, 165, 0), (0, 128, 255), (0, 200, 0), (200, 0, 200), (255, 0, 0))
GT_COLOR = (0, 255, 0)
PRED_COLOR = (255, 0, 0)


def draw_boxes(image: Image.Image, boxes, color, width: int = 3) -> None:
    """Draw normalised ``Box``es (or ``(cx, cy, w, h)`` tuples) onto ``image`` in place."""
    draw = ImageDraw.Draw(image)
    w_px, h_px = image.size
    for box in boxes:
        cx, cy, bw, bh = box.cx, box.cy, box.w, box.h
        x1 = (cx - bw / 2) * w_px
        y1 = (cy - bh / 2) * h_px
        x2 = (cx + bw / 2) * w_px
        y2 = (cy + bh / 2) * h_px
        draw.rectangle((x1, y1, x2, y2), outline=color, width=width)


def predict_boxes(weights: str, image_path: Path, imgsz: int, conf: float, device: str):
    """Run one image through Ultralytics; returns ``[(cx, cy, w, h, cls, score), ...]``."""
    from ultralytics import YOLO

    result = YOLO(weights).predict(source=str(image_path), imgsz=imgsz, conf=conf, device=device, verbose=False)[0]
    height, width = result.orig_shape
    out = []
    for box in result.boxes:
        x1, y1, x2, y2 = (float(v) for v in box.xyxy[0])
        out.append(((x1 + x2) / 2 / width, (y1 + y2) / 2 / height, (x2 - x1) / width, (y2 - y1) / height,
                    int(box.cls[0]), float(box.conf[0])))
    return out


def parse_args(argv=None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--data", required=True, help="the fold's osf_fold_K.yaml")
    parser.add_argument("--split", default="val", choices=("train", "val"))
    parser.add_argument("--weights", default=None, help="a checkpoint; omit for ground truth only")
    parser.add_argument("--imgsz", type=int, default=config.DEFAULT_IMGSZ)
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument("--device", default="0")
    parser.add_argument("--limit", type=int, default=12)
    parser.add_argument("--out", type=Path, required=True)
    return parser.parse_args(argv)


def main(argv=None) -> None:
    args = parse_args(argv)
    fold_dir = Path(args.data).resolve().parent
    images_dir = fold_dir / "images" / args.split
    label_file = config.LABEL_FILE

    labels = read_labels(label_file, config.NUM_CLASSES) if label_file.exists() else {}
    args.out.mkdir(parents=True, exist_ok=True)

    for image_path in sorted(images_dir.glob("*.png"))[: args.limit]:
        image = Image.open(image_path).convert("RGB")
        draw_boxes(image, labels.get(int(image_path.stem), []), GT_COLOR)
        if args.weights:
            preds = predict_boxes(args.weights, image_path, args.imgsz, args.conf, args.device)
            draw_boxes(image, preds, PRED_COLOR)
        image.save(args.out / image_path.name)
    print(f"{min(args.limit, len(list(images_dir.glob('*.png'))))} overlay(s) -> {args.out}")


if __name__ == "__main__":
    main()
