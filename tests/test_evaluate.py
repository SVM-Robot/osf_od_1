"""Big-box filtering used for the with/without report."""

from __future__ import annotations

import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from src import config  # noqa: E402
from src.evaluate import build_filtered_split, filter_label_lines, is_big_box  # noqa: E402


def test_is_big_box_thresholds_on_area():
    assert is_big_box(0.5, 0.5, 0.9, 0.9, 0.7)          # 0.81 > 0.7
    assert not is_big_box(0.5, 0.5, 0.2, 0.4, 0.7)      # 0.08 <= 0.7


def test_filter_keeps_small_boxes_and_drops_scene_wide_ones():
    lines = [
        "0 0.5 0.5 0.2 0.3",   # 0.06 -> kept
        "4 0.5 0.5 0.95 0.95",  # 0.9025 -> dropped
        "1 0.1 0.1 0.01 0.01",  # tiny -> kept
    ]
    assert filter_label_lines(lines, 0.7) == ["0 0.5 0.5 0.2 0.3", "1 0.1 0.1 0.01 0.01"]


def test_build_filtered_split_keeps_labels_next_to_the_listed_images(tmp_path):
    fold_dir = tmp_path / "fold_0"
    (fold_dir / "labels" / "val").mkdir(parents=True)
    (fold_dir / "images" / "val").mkdir(parents=True)
    (fold_dir / "images" / "val" / "1.png").write_bytes(b"")
    (fold_dir / "images" / "val" / "2.png").write_bytes(b"")
    (fold_dir / "labels" / "val" / "1.txt").write_text("0 0.5 0.5 0.2 0.3\n4 0.5 0.5 0.95 0.95\n")

    yaml_path = build_filtered_split(fold_dir, "val", 0.7)

    kept = (fold_dir / "_lte70" / "labels" / "val" / "1.txt").read_text()
    assert kept == "0 0.5 0.5 0.2 0.3\n"
    assert (fold_dir / "_lte70" / "images").is_symlink()
    text = yaml_path.read_text()
    assert f"nc: {config.NUM_CLASSES}" in text
    # val must be the list, so that Ultralytics resolves labels inside _lte70 instead of the fold
    val = Path(text.split("val: ")[1].splitlines()[0])
    assert val.name == "val_images.txt" and val.read_text().splitlines() == [
        str(fold_dir / "_lte70" / "images" / "val" / name) for name in ("1.png", "2.png")
    ]
    assert (fold_dir / "_lte70" / "labels" / "val" / "2.txt").read_text() == ""
