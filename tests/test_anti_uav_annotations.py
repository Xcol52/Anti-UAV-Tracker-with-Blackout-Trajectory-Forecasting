import json

import numpy as np

from src.perception.anti_uav.annotations import (
    load_annotation,
)


def test_load_annotation_accepts_absent_empty_rectangle(
    tmp_path,
) -> None:
    annotation_path = tmp_path / "visible.json"

    annotation_path.write_text(
        json.dumps(
            {
                "exist": [1, 0, 1],
                "gt_rect": [
                    [10, 20, 30, 40],
                    [],
                    [50, 60, 70, 80],
                ],
            }
        ),
        encoding="utf-8",
    )

    annotation = load_annotation(annotation_path)

    assert annotation.exist.tolist() == [1, 0, 1]
    assert annotation.rectangles.shape == (3, 4)
    assert annotation.correction_count == 0

    np.testing.assert_array_equal(
        annotation.rectangles[1],
        [0.0, 0.0, 0.0, 0.0],
    )


def test_load_annotation_corrects_empty_visible_rectangle(
    tmp_path,
) -> None:
    annotation_path = tmp_path / "visible.json"

    annotation_path.write_text(
        json.dumps(
            {
                "exist": [1, 1, 1],
                "gt_rect": [
                    [10, 20, 30, 40],
                    [],
                    [50, 60, 70, 80],
                ],
            }
        ),
        encoding="utf-8",
    )

    annotation = load_annotation(annotation_path)

    assert annotation.exist.tolist() == [1, 0, 1]
    assert annotation.correction_count == 1
    assert annotation.corrected_invalid_visible_frames == (1,)

    np.testing.assert_array_equal(
        annotation.rectangles[1],
        [0.0, 0.0, 0.0, 0.0],
    )


def test_load_annotation_corrects_zero_width(
    tmp_path,
) -> None:
    annotation_path = tmp_path / "visible.json"

    annotation_path.write_text(
        json.dumps(
            {
                "exist": [1, 1],
                "gt_rect": [
                    [10, 20, 0, 40],
                    [50, 60, 70, 80],
                ],
            }
        ),
        encoding="utf-8",
    )

    annotation = load_annotation(annotation_path)

    assert annotation.exist.tolist() == [0, 1]
    assert annotation.correction_count == 1
    assert annotation.corrected_invalid_visible_frames == (0,)

    np.testing.assert_array_equal(
        annotation.rectangles[0],
        [0.0, 0.0, 0.0, 0.0],
    )


def test_load_annotation_corrects_negative_height(
    tmp_path,
) -> None:
    annotation_path = tmp_path / "visible.json"

    annotation_path.write_text(
        json.dumps(
            {
                "exist": [1],
                "gt_rect": [
                    [10, 20, 30, -4],
                ],
            }
        ),
        encoding="utf-8",
    )

    annotation = load_annotation(annotation_path)

    assert annotation.exist.tolist() == [0]
    assert annotation.correction_count == 1

    np.testing.assert_array_equal(
        annotation.rectangles[0],
        [0.0, 0.0, 0.0, 0.0],
    )
