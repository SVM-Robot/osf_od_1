"""Parsing and mask helpers - the parts that need neither torch nor Ultralytics."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from src.dataset import (  # noqa: E402
    Box,
    fold_partition,
    mask_fraction,
    no_data_mask,
    parse_annotations,
    read_grouped_splits,
    read_labels,
)

ANN = (
    "annotations:id:1,image_id:1,category_id:3,bbox:0.5,0.5,0.1,0.2,"
    "id:2,image_id:1,category_id:1,bbox:0.1,0.1,0.02,0.02,"
    "id:3,image_id:2,category_id:5,bbox:0.25,0.5,0.5,0.5"
)


def test_parse_groups_records_by_image_and_zero_indexes_the_class():
    labels = parse_annotations(ANN)
    assert set(labels) == {1, 2}
    assert labels[1][0] == Box(cls=2, cx=0.55, cy=0.6, w=0.1, h=0.2)  # 0.5,0.5 top-left
    assert labels[1][1].cls == 0  # category_id 1 -> class 0
    assert labels[2][0].cls == 4  # category_id 5 -> class 4


def test_parse_reads_the_bbox_as_coco_top_left_plus_size():
    box = parse_annotations("annotations:id:1,image_id:1,category_id:1,bbox:0,0,0.2,0.4")[1][0]
    assert box == Box(cls=0, cx=0.1, cy=0.2, w=0.2, h=0.4)
    cls, cx, cy, w, h = (float(v) for v in box.as_yolo().split())
    assert (cx - w / 2, cy - h / 2) == (0.0, 0.0)  # round-trips to the file's top-left


def test_parse_rejects_a_category_outside_the_configured_range():
    with pytest.raises(ValueError):
        parse_annotations("annotations:id:1,image_id:1,category_id:6,bbox:0.1,0.1,0.1,0.1", num_classes=5)


def test_read_labels_roundtrips_a_file(tmp_path):
    path = tmp_path / "label.txt"
    path.write_text(ANN)
    assert read_labels(path)[2] == [Box(cls=4, cx=0.5, cy=0.75, w=0.5, h=0.5)]


def test_as_yolo_clamps_into_the_unit_square():
    line = Box(cls=1, cx=1.2, cy=-0.1, w=0.9, h=0.5).as_yolo()
    values = [float(v) for v in line.split()]
    assert values[0] == 1 and all(0.0 <= v <= 1.0 for v in values[1:])


def test_fold_partition_is_the_complement():
    sample_to_fold = {1: 0, 2: 1, 3: 0, 4: 4}
    train, val = fold_partition(sample_to_fold, 0)
    assert val == [1, 3]
    assert train == [2, 4]


def test_read_grouped_splits(tmp_path):
    path = tmp_path / "splits_grouped.csv"
    path.write_text("sample_id,group_id,fold\n1,2724,4\n2,0,2\n")
    assert read_grouped_splits(path) == {1: 4, 2: 2}


def test_mask_fraction_measures_the_fill_inside_the_box():
    image = np.full((100, 100), 50, dtype=np.uint8)
    image[:50, :50] = 255  # top-left quadrant is fill
    assert mask_fraction(image, Box(0, 0.25, 0.25, 0.4, 0.4), 250) == pytest.approx(1.0)
    assert mask_fraction(image, Box(0, 0.75, 0.75, 0.4, 0.4), 250) == pytest.approx(0.0)


def test_mask_fraction_ignores_empty_boxes():
    image = np.full((10, 10), 40, dtype=np.uint8)
    assert mask_fraction(image, Box(0, 0.5, 0.5, 0.0, 0.0), 250) == 0.0


def test_zero_band_counts_as_no_data():
    image = np.full((100, 100), 40, dtype=np.uint8)
    image[:50, :50] = 0  # a 0 band, not the 255 fill
    assert no_data_mask(image).sum() == 2500
    assert mask_fraction(image, Box(0, 0.25, 0.25, 0.4, 0.4), 250) == pytest.approx(1.0)
    assert mask_fraction(image, Box(0, 0.25, 0.25, 0.4, 0.4), 250, zero_is_no_data=False) == pytest.approx(0.0)
