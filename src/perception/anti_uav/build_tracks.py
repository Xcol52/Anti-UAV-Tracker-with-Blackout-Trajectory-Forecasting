"""Build canonical raw and camera-stabilized Anti-UAV trajectories."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from src.perception.anti_uav.annotations import (
    annotation_dataframe,
    load_annotation,
    probe_video,
)


HOMOGRAPHY_COLUMNS = [
    "h00",
    "h01",
    "h02",
    "h10",
    "h11",
    "h12",
    "h20",
    "h21",
    "h22",
]


def transform_point(
    u: float,
    v: float,
    homography: np.ndarray,
) -> tuple[float, float]:
    """Transform one image point through a homography."""
    if not np.isfinite([u, v]).all():
        return np.nan, np.nan

    point = np.asarray([u, v, 1.0], dtype=np.float64)
    transformed = homography @ point

    if (
        not np.isfinite(transformed).all()
        or abs(transformed[2]) < 1e-12
    ):
        return np.nan, np.nan

    transformed /= transformed[2]
    return float(transformed[0]), float(transformed[1])


def validate_frame_table(
    table: pd.DataFrame,
    name: str,
    frame_count: int,
) -> None:
    """Validate one-row-per-frame table structure."""
    if "frame" not in table.columns:
        raise ValueError(f"{name} table has no frame column")

    if table["frame"].duplicated().any():
        raise ValueError(f"{name} table contains duplicate frames")

    expected = np.arange(frame_count, dtype=np.int64)
    actual = np.sort(table["frame"].to_numpy(dtype=np.int64))

    if not np.array_equal(actual, expected):
        raise ValueError(
            f"{name} frames must be exactly 0 through "
            f"{frame_count - 1}"
        )


def build_tracks(
    video_path: Path,
    annotation_path: Path,
    detections_path: Path,
    camera_motion_path: Path,
    output_path: Path,
    sequence_id: str,
    split: str,
) -> pd.DataFrame:
    """Merge detection, annotation, and stabilization information."""
    metadata = probe_video(video_path)
    annotation = load_annotation(annotation_path)
    ground_truth = annotation_dataframe(annotation, metadata)

    detections = pd.read_csv(detections_path)
    camera_motion = pd.read_csv(camera_motion_path)

    validate_frame_table(
        detections,
        "Detection",
        metadata.frame_count,
    )
    validate_frame_table(
        camera_motion,
        "Camera-motion",
        metadata.frame_count,
    )

    missing_homography = set(HOMOGRAPHY_COLUMNS).difference(
        camera_motion.columns
    )

    if missing_homography:
        raise ValueError(
            "Camera-motion CSV is missing homography columns: "
            f"{sorted(missing_homography)}"
        )

    table = detections.merge(
        ground_truth.drop(columns=["timestamp_s"]),
        on="frame",
        how="inner",
        validate="one_to_one",
    )

    motion_columns = [
        "frame",
        "camera_transform_valid",
        "camera_pair_valid",
        "camera_match_count",
        "camera_inlier_count",
        "camera_inlier_ratio",
        *HOMOGRAPHY_COLUMNS,
    ]

    table = table.merge(
        camera_motion[motion_columns],
        on="frame",
        how="inner",
        validate="one_to_one",
    )

    detection_stabilized = []
    truth_stabilized = []

    for row in table.itertuples(index=False):
        homography = np.asarray(
            [getattr(row, column) for column in HOMOGRAPHY_COLUMNS],
            dtype=np.float64,
        ).reshape(3, 3)

        detection_stabilized.append(
            transform_point(
                float(row.u_raw),
                float(row.v_raw),
                homography,
            )
        )

        truth_stabilized.append(
            transform_point(
                float(row.gt_u_raw),
                float(row.gt_v_raw),
                homography,
            )
        )

    table["u_stabilized"] = [
        point[0] for point in detection_stabilized
    ]
    table["v_stabilized"] = [
        point[1] for point in detection_stabilized
    ]
    table["gt_u_stabilized"] = [
        point[0] for point in truth_stabilized
    ]
    table["gt_v_stabilized"] = [
        point[1] for point in truth_stabilized
    ]

    table["sequence_id"] = sequence_id
    table["split"] = split
    table["modality"] = "visible"

    preferred_columns = [
        "sequence_id",
        "split",
        "modality",
        "frame",
        "timestamp_s",
        "timestamp_source",
        "fps",
        "image_width",
        "image_height",
        "detected",
        "class_id",
        "detection_confidence",
        "u_raw",
        "v_raw",
        "u_stabilized",
        "v_stabilized",
        "width",
        "height",
        "x_min",
        "y_min",
        "x_max",
        "y_max",
        "ground_truth_visible",
        "gt_u_raw",
        "gt_v_raw",
        "gt_u_stabilized",
        "gt_v_stabilized",
        "gt_x",
        "gt_y",
        "gt_width",
        "gt_height",
        "camera_transform_valid",
        "camera_pair_valid",
        "camera_match_count",
        "camera_inlier_count",
        "camera_inlier_ratio",
        *HOMOGRAPHY_COLUMNS,
    ]

    table = table[preferred_columns]

    output_path.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(output_path, index=False)

    print(f"Sequence:               {sequence_id}")
    print(f"Frames:                 {len(table)}")
    print(
        f"Detected frames:        "
        f"{int(table['detected'].sum())}"
    )
    print(
        f"Ground-truth visible:   "
        f"{int(table['ground_truth_visible'].sum())}"
    )
    print(
        f"Valid camera transforms:"
        f" {100.0 * table['camera_transform_valid'].mean():.2f}%"
    )
    print(f"Output:                 {output_path}")

    return table


def main() -> None:
    parser = argparse.ArgumentParser()

    parser.add_argument("--video", type=Path, required=True)
    parser.add_argument("--annotation", type=Path, required=True)
    parser.add_argument("--detections", type=Path, required=True)
    parser.add_argument("--camera-motion", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--sequence-id", required=True)
    parser.add_argument(
        "--split",
        choices=("train", "val", "test"),
        required=True,
    )

    args = parser.parse_args()

    build_tracks(
        video_path=args.video.expanduser().resolve(),
        annotation_path=args.annotation.expanduser().resolve(),
        detections_path=args.detections.expanduser().resolve(),
        camera_motion_path=args.camera_motion.expanduser().resolve(),
        output_path=args.output.expanduser().resolve(),
        sequence_id=args.sequence_id,
        split=args.split,
    )


if __name__ == "__main__":
    main()