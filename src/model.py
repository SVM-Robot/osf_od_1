"""VNMKJ YOLO11 detector - the one place the experiment touches Ultralytics.

The model, loss, trainer and metrics are the **official Ultralytics YOLO11**; there is no
local detector code.  This module only holds the choices the experiment pins down, so the
Slurm wrappers stay thin:

* which weights are built (``yolo11n.yaml`` from scratch, or a ``.pt`` checkpoint);
* the augmentation policy;
* the validation operating point and the JSON metric record.

Usage (this is what ``scripts/j_train.sh`` runs)::

    python -m src.model train  --data datasets/osf/fold_0/osf_fold_0.yaml \\
        --project runs/osf_od_1 --name fold_0
    python -m src.model val    --weights runs/osf_od_1/fold_0/weights/best.pt \\
        --data datasets/osf/fold_0/osf_fold_0.yaml --split val \\
        --project runs/osf_od_1 --name fold_0_val --metrics-json runs/.../val_metrics.json
    python -m src.model predict --weights runs/osf_od_1/fold_0/weights/best.pt \\
        --source datasets/osf/fold_0/images/val
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from ultralytics import YOLO

#: ``yolo11n.yaml`` builds the architecture from scratch; a ``.pt`` path loads weights.
FROM_SCRATCH = "yolo11n.yaml"
PRETRAINED = "weights/yolo11n.pt"

#: Ultralytics' own validation defaults, recorded with every score so a number can be
#: reproduced without guessing: decode at conf 0.001, NMS iou 0.7, at most 300 boxes.
#: Ultralytics' NMS is class-aware by default, which the 928 cross-class overlaps need.
VAL_DEFAULTS = dict(conf=0.001, iou=0.7, max_det=300)

#: Augmentation policy.  The chips are wide and the targets small, so Ultralytics' default
#: mosaic / scale / rotate would shrink the ~7 px oil boxes further; only the horizontal
#: flip is kept (it is an exact mirror, hence label-preserving).  Kept in code, not in the
#: job script, so a TAG/IMGSZ ablation changes nothing else.
AUGMENTATION = dict(
    mosaic=0.0,
    close_mosaic=0,
    scale=0.0,
    translate=0.0,
    degrees=0.0,
    shear=0.0,
    perspective=0.0,
    flipud=0.0,
    fliplr=0.5,
    hsv_h=0.0,
    hsv_s=0.0,
    hsv_v=0.0,
)


class YOLO11Detector:
    """Five-class YOLO11 detector over the VNMKJ SAR chips.

    A thin wrapper: ``train`` / ``val`` / ``predict`` forward to the official Ultralytics
    model, with the experiment's defaults merged in.
    """

    def __init__(self, weights: str = FROM_SCRATCH) -> None:
        self.weights = weights
        self.model = YOLO(weights)

    def train(self, data: str, **kwargs):
        """``yolo detect train``; caller kwargs override the augmentation defaults."""
        return self.model.train(data=data, **{**AUGMENTATION, **kwargs})

    def val(self, data: str, split: str = "val", **kwargs):
        """``yolo detect val`` at the recorded operating point."""
        return self.model.val(data=data, split=split, **{**VAL_DEFAULTS, **kwargs})

    def predict(self, source: str, **kwargs):
        """``yolo detect predict`` (draws and saves the boxes)."""
        return self.model.predict(source=source, **kwargs)


def metrics_record(metrics, *, weights: str, data: str, split: str, imgsz: int) -> dict:
    """The headline validation numbers as a JSON-ready dict.

    ``results_dict`` already carries mAP50, mAP50-95, precision and recall (the last two at
    the max-F1 confidence, so the best F1 is ``2PR/(P+R)``) plus the speed.
    """
    precision, recall = float(metrics.box.mp), float(metrics.box.mr)
    return {
        "weights": weights,
        "data": data,
        "split": split,
        "imgsz": int(imgsz),
        **VAL_DEFAULTS,
        "f1_at_max_f1": (2 * precision * recall / (precision + recall)) if (precision + recall) else 0.0,
        "speed_ms_per_image": {k: float(v) for k, v in metrics.speed.items()},
        **{k: float(v) for k, v in metrics.results_dict.items()},
    }


def parse_args(argv=None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    sub = parser.add_subparsers(dest="command", required=True)

    train = sub.add_parser("train", help="train one fold")
    train.add_argument("--data", required=True, help="the fold's osf_fold_K.yaml")
    train.add_argument("--weights", default=FROM_SCRATCH, help="'.yaml' from scratch, or a .pt path")
    train.add_argument("--imgsz", type=int, default=1536)
    train.add_argument("--epochs", type=int, default=100)
    train.add_argument("--patience", type=int, default=20)
    train.add_argument("--batch", type=int, default=4)
    train.add_argument("--workers", type=int, default=4)
    train.add_argument("--cache", default="ram")
    train.add_argument("--device", default="0")
    train.add_argument("--seed", type=int, default=0)
    train.add_argument("--project", required=True, help="output root")
    train.add_argument("--name", required=True, help="run name under --project (fold_K)")
    train.add_argument("--amp", action="store_true", help="mixed precision (off: keeps runs comparable)")

    val = sub.add_parser("val", help="score a checkpoint on a split")
    val.add_argument("--weights", required=True)
    val.add_argument("--data", required=True)
    val.add_argument("--split", default="val", choices=("train", "val"))
    val.add_argument("--imgsz", type=int, default=1536)
    val.add_argument("--batch", type=int, default=4)
    val.add_argument("--device", default="0")
    val.add_argument("--project", required=True)
    val.add_argument("--name", required=True)
    val.add_argument("--metrics-json", type=Path, default=None, help="where to write the metric record")

    predict = sub.add_parser("predict", help="draw boxes on images")
    predict.add_argument("--weights", required=True)
    predict.add_argument("--source", required=True)
    predict.add_argument("--imgsz", type=int, default=1536)
    predict.add_argument("--conf", type=float, default=0.25)
    predict.add_argument("--device", default="0")

    return parser.parse_args(argv)


def main(argv=None) -> None:
    args = parse_args(argv)

    if args.command == "train":
        YOLO11Detector(args.weights).train(
            data=args.data,
            imgsz=args.imgsz,
            epochs=args.epochs,
            patience=args.patience,
            batch=args.batch,
            workers=args.workers,
            cache=args.cache,
            device=args.device,
            seed=args.seed,
            amp=args.amp,
            project=args.project,
            name=args.name,
            exist_ok=True,
            plots=True,
        )
    elif args.command == "val":
        metrics = YOLO11Detector(args.weights).val(
            data=args.data,
            split=args.split,
            imgsz=args.imgsz,
            batch=args.batch,
            device=args.device,
            plots=True,
            project=args.project,
            name=args.name,
            exist_ok=True,
        )
        record = metrics_record(
            metrics, weights=args.weights, data=args.data, split=args.split, imgsz=args.imgsz
        )
        print(json.dumps(record, indent=2, sort_keys=True))
        if args.metrics_json:
            out = Path(args.metrics_json)
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_text(json.dumps(record, indent=2, sort_keys=True) + "\n")
            print(f"metrics -> {out}")
    else:
        YOLO11Detector(args.weights).predict(
            source=args.source, imgsz=args.imgsz, conf=args.conf, device=args.device, save=True
        )


if __name__ == "__main__":
    main()
