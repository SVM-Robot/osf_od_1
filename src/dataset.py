"""Parse the VNMKJ annotations, splits and mask.

``label/label.txt`` is a single line of records of the form::

    annotations:id:1,image_id:1,category_id:3,bbox:0.175,0.682,0.027,0.035,id:2,...

i.e. repeated ``id:<n>,image_id:<n>,category_id:<n>,bbox:<x_min>,<y_min>,<w>,<h>`` with the
bbox normalised to ``[0, 1]`` and ``(x_min, y_min)`` the **top-left corner** (COCO convention:
``x_min + w <= 1`` and ``y_min + h <= 1`` hold for every box of the file, and boxes flush with
the border have ``x_min == 0`` / ``y_min == 0``).  ``Box`` stores the equivalent centre form
``cx = x_min + w/2, cy = y_min + h/2``, which is what YOLO labels and the drawing helpers want.
``category_id`` is 1..5 = ``bs,lw,os,rc,si`` and is stored here 0-indexed, which is what YOLO
labels need.

The split tables (``additional_ds_info/splits_grouped.csv``) assign each ``sample_id`` to a
fold; groups are kept intact, so a fold is a leakage-free held-out set.
"""

from __future__ import annotations

import csv
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image

#: one annotation record; bbox fields are matched as decimal numbers so the inner commas
#: (which are also the record separators) never confuse the scan.
ANN_RE = re.compile(
    r"id:(\d+),image_id:(\d+),category_id:(\d+),"
    r"bbox:([-\d.eE+]+),([-\d.eE+]+),([-\d.eE+]+),([-\d.eE+]+)"
)


@dataclass(frozen=True)
class Box:
    """One annotation, normalised centre form, ``cls`` 0-indexed."""

    cls: int
    cx: float
    cy: float
    w: float
    h: float

    @property
    def area(self) -> float:
        """Fraction of the chip covered by the box."""
        return self.w * self.h

    def as_yolo(self) -> str:
        """The ``cls cx cy w h`` label line, clamped to the unit square."""
        clamp = lambda v: min(max(v, 0.0), 1.0)  # noqa: E731
        return f"{self.cls} {clamp(self.cx):.6f} {clamp(self.cy):.6f} {clamp(self.w):.6f} {clamp(self.h):.6f}"


def parse_annotations(text: str, num_classes: int = 5) -> dict[int, list[Box]]:
    """ANN text -> ``{image_id: [Box, ...]}``."""
    out: dict[int, list[Box]] = {}
    for _id, image_id, category_id, x, y, w, h in ANN_RE.findall(text):
        cls = int(category_id) - 1
        if not 0 <= cls < num_classes:
            raise ValueError(f"category_id {category_id} outside 1..{num_classes}")
        bw, bh = float(w), float(h)
        out.setdefault(int(image_id), []).append(
            Box(cls, float(x) + bw / 2, float(y) + bh / 2, bw, bh)  # top-left -> centre
        )
    return out


def read_labels(path: Path | str, num_classes: int = 5) -> dict[int, list[Box]]:
    return parse_annotations(Path(path).read_text(), num_classes)


def read_grouped_splits(path: Path | str) -> dict[int, int]:
    """``splits_grouped.csv`` -> ``{sample_id: fold}``."""
    with Path(path).open() as handle:
        return {int(row["sample_id"]): int(row["fold"]) for row in csv.DictReader(handle)}


def fold_partition(sample_to_fold: dict[int, int], fold: int) -> tuple[list[int], list[int]]:
    """``(train_ids, val_ids)`` for one fold; ``val`` is the fold, sorted for determinism."""
    train = sorted(sid for sid, k in sample_to_fold.items() if k != fold)
    val = sorted(sid for sid, k in sample_to_fold.items() if k == fold)
    return train, val


def image_size(path: Path | str) -> tuple[int, int]:
    with Image.open(path) as image:
        return image.size  # (width, height)


def no_data_mask(image: np.ndarray, threshold: int = 250, zero_is_no_data: bool = True) -> np.ndarray:
    """Boolean no-data mask: the ``>= threshold`` fill and (optionally) the ``0`` band.

    Both are fill, not backscatter - ``detailed_dataset_info.md`` says to mask ``255/0``.
    """
    mask = image >= threshold
    if zero_is_no_data:
        mask |= image == 0
    return mask


def mask_fraction(
    image: np.ndarray, box: Box, threshold: int = 250, zero_is_no_data: bool = True
) -> float:
    """Share of the box covered by the no-data fill (``pixel >= threshold`` or ``0``)."""
    height, width = image.shape[:2]
    x1 = max(0, int((box.cx - box.w / 2) * width))
    y1 = max(0, int((box.cy - box.h / 2) * height))
    x2 = min(width, int(round((box.cx + box.w / 2) * width)))
    y2 = min(height, int(round((box.cy + box.h / 2) * height)))
    if x2 <= x1 or y2 <= y1:
        return 0.0
    crop = image[y1:y2, x1:x2]
    return float(no_data_mask(crop, threshold, zero_is_no_data).mean())
