"""The split + ANN -> Ultralytics layout conversion: labels, mask dropping, mirrored trees."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from PIL import Image

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from src import config  # noqa: E402
from src.dataset import parse_annotations  # noqa: E402
from src.prepare_dataset import check_fold, convert_fold, write_yaml  # noqa: E402


def _image(path: Path, size: tuple[int, int], value: int = 60) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(np.full((size[1], size[0]), value, dtype=np.uint8), "L").save(path)


def _fixture(tmp_path: Path):
    """Two chips: one ordinary, one whose only box sits on the white fill."""
    image_dir = tmp_path / "image"
    _image(image_dir / "1.png", (100, 50))
    white = np.zeros((50, 100), dtype=np.uint8)
    white[:, 50:] = 255
    Image.fromarray(white, "L").save(image_dir / "2.png")

    labels = parse_annotations(
        "annotations:id:1,image_id:1,category_id:3,bbox:0.5,0.5,0.2,0.4,"
        "id:2,image_id:2,category_id:1,bbox:0.75,0.5,0.2,0.4",
        config.NUM_CLASSES,
    )
    return image_dir, labels


def test_labels_are_normalised_and_trees_mirror(tmp_path):
    image_dir, labels = _fixture(tmp_path)
    out = tmp_path / "out"
    # fold 0 holds sample 2; sample 1 is therefore in train
    counts = convert_fold(0, {1: 1, 2: 0}, image_dir, labels, out, max_mask_frac=None)

    assert counts["train"] == {"images": 1, "boxes": 1, "masked_dropped": 0}
    assert counts["val"] == {"images": 1, "boxes": 1, "masked_dropped": 0}
    fold_dir = out / "fold_0"
    line = (fold_dir / "labels" / "train" / "1.txt").read_text().split()
    # bbox 0.5,0.5,0.2,0.4 is top-left -> centre 0.6,0.7; category_id 3 -> class 2
    assert line == ["2", "0.600000", "0.700000", "0.200000", "0.400000"]
    check_fold(fold_dir)


def test_masked_box_is_dropped_and_flagged(tmp_path):
    image_dir, labels = _fixture(tmp_path)
    out = tmp_path / "out"
    counts = convert_fold(0, {1: 1, 2: 0}, image_dir, labels, out, max_mask_frac=0.5)

    # chip 2's box lies fully on the >=250 fill -> dropped, leaving an empty label file
    assert counts["val"]["boxes"] == 0 and counts["val"]["masked_dropped"] == 1
    assert (out / "fold_0" / "labels" / "val" / "2.txt").read_text() == ""


def test_keep_masked_keeps_the_box(tmp_path):
    image_dir, labels = _fixture(tmp_path)
    out = tmp_path / "out"
    counts = convert_fold(0, {1: 1, 2: 0}, image_dir, labels, out, max_mask_frac=None)
    assert counts["val"]["boxes"] == 1 and counts["val"]["masked_dropped"] == 0


def test_duplicate_rows_are_written_once(tmp_path):
    image_dir = _fixture(tmp_path)[0]
    dup = parse_annotations(
        "annotations:id:1,image_id:1,category_id:3,bbox:0.5,0.5,0.2,0.4,"
        "id:2,image_id:1,category_id:3,bbox:0.5,0.5,0.2,0.4",
        config.NUM_CLASSES,
    )
    out = tmp_path / "out"
    counts = convert_fold(0, {1: 1}, image_dir, dup, out, max_mask_frac=None)
    assert counts["train"]["boxes"] == 1
    assert len((out / "fold_0" / "labels" / "train" / "1.txt").read_text().splitlines()) == 1


def test_yaml_describes_the_tree(tmp_path):
    out = tmp_path / "out"
    (out / "images" / "train").mkdir(parents=True)
    (out / "images" / "val").mkdir(parents=True)
    yaml_path = out / "osf_fold_0.yaml"
    write_yaml(yaml_path, out)

    text = yaml_path.read_text()
    assert f"path: {out.resolve()}" in text
    for key in (
        "train: images/train",
        "val: images/val",
        "names: [bs, lw, os, rc, si]",
        f"nc: {config.NUM_CLASSES}",
    ):
        assert key in text
