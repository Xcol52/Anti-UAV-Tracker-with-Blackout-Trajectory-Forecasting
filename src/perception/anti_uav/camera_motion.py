"""Estimate camera motion using background features and RANSAC homographies."""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np
import pandas as pd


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


def make_feature_mask(
    image_shape: tuple[int, int],
    detection_row: pd.Series | None,
    padding: int,
    scale_x: float,
    scale_y: float,
) -> np.ndarray:
    """Create an ORB mask that excludes the detected drone."""
    height, width = image_shape
    mask = np.full((height, width), 255, dtype=np.uint8)

    if detection_row is None:
        return mask

    if int(detection_row.get("detected", 0)) != 1:
        return mask

    values = [
        detection_row.get("x_min", np.nan),
        detection_row.get("y_min", np.nan),
        detection_row.get("x_max", np.nan),
        detection_row.get("y_max", np.nan),
    ]

    if not np.isfinite(values).all():
        return mask

    x_min = int(round(values[0] * scale_x)) - padding
    y_min = int(round(values[1] * scale_y)) - padding
    x_max = int(round(values[2] * scale_x)) + padding
    y_max = int(round(values[3] * scale_y)) + padding

    x_min = max(0, min(width - 1, x_min))
    y_min = max(0, min(height - 1, y_min))
    x_max = max(0, min(width - 1, x_max))
    y_max = max(0, min(height - 1, y_max))

    if x_max > x_min and y_max > y_min:
        cv2.rectangle(
            mask,
            (x_min, y_min),
            (x_max, y_max),
            color=0,
            thickness=-1,
        )

    return mask


def resize_gray(
    frame: np.ndarray,
    max_width: int,
) -> tuple[np.ndarray, float, float]:
    """Convert to grayscale and optionally resize for feature extraction."""
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    original_height, original_width = gray.shape

    if max_width <= 0 or original_width <= max_width:
        return gray, 1.0, 1.0

    scale = max_width / original_width
    resized_width = max_width
    resized_height = max(1, int(round(original_height * scale)))

    resized = cv2.resize(
        gray,
        (resized_width, resized_height),
        interpolation=cv2.INTER_AREA,
    )

    return (
        resized,
        resized_width / original_width,
        resized_height / original_height,
    )


def estimate_current_to_previous(
    previous_gray: np.ndarray,
    current_gray: np.ndarray,
    previous_mask: np.ndarray,
    current_mask: np.ndarray,
    orb: cv2.ORB,
    ratio_threshold: float,
    ransac_threshold: float,
    minimum_matches: int,
) -> tuple[np.ndarray | None, int, int, float]:
    """Estimate a homography mapping the current frame into the previous."""
    previous_keypoints, previous_descriptors = orb.detectAndCompute(
        previous_gray,
        previous_mask,
    )
    current_keypoints, current_descriptors = orb.detectAndCompute(
        current_gray,
        current_mask,
    )

    if (
        previous_descriptors is None
        or current_descriptors is None
        or len(previous_keypoints) < minimum_matches
        or len(current_keypoints) < minimum_matches
    ):
        return None, 0, 0, 0.0

    matcher = cv2.BFMatcher(
        cv2.NORM_HAMMING,
        crossCheck=False,
    )

    candidate_matches = matcher.knnMatch(
        current_descriptors,
        previous_descriptors,
        k=2,
    )

    good_matches = []

    for pair in candidate_matches:
        if len(pair) != 2:
            continue

        nearest, second = pair

        if nearest.distance < ratio_threshold * second.distance:
            good_matches.append(nearest)

    if len(good_matches) < minimum_matches:
        return None, len(good_matches), 0, 0.0

    current_points = np.float32(
        [
            current_keypoints[match.queryIdx].pt
            for match in good_matches
        ]
    ).reshape(-1, 1, 2)

    previous_points = np.float32(
        [
            previous_keypoints[match.trainIdx].pt
            for match in good_matches
        ]
    ).reshape(-1, 1, 2)

    homography, inlier_mask = cv2.findHomography(
        current_points,
        previous_points,
        method=cv2.RANSAC,
        ransacReprojThreshold=ransac_threshold,
    )

    if homography is None or inlier_mask is None:
        return None, len(good_matches), 0, 0.0

    if not np.isfinite(homography).all():
        return None, len(good_matches), 0, 0.0

    if abs(np.linalg.det(homography)) < 1e-12:
        return None, len(good_matches), 0, 0.0

    inlier_count = int(inlier_mask.ravel().sum())
    inlier_ratio = inlier_count / len(good_matches)

    return (
        homography.astype(np.float64),
        len(good_matches),
        inlier_count,
        float(inlier_ratio),
    )


def convert_small_to_original_homography(
    homography_small: np.ndarray,
    current_scale_x: float,
    current_scale_y: float,
    previous_scale_x: float,
    previous_scale_y: float,
) -> np.ndarray:
    """Convert a resized-image homography into original pixel coordinates."""
    current_scale = np.array(
        [
            [current_scale_x, 0.0, 0.0],
            [0.0, current_scale_y, 0.0],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )
    previous_scale = np.array(
        [
            [previous_scale_x, 0.0, 0.0],
            [0.0, previous_scale_y, 0.0],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )

    homography_original = (
        np.linalg.inv(previous_scale)
        @ homography_small
        @ current_scale
    )

    homography_original /= homography_original[2, 2]
    return homography_original


def estimate_camera_motion(
    video_path: Path,
    detections_path: Path,
    output_path: Path,
    max_width: int,
    feature_count: int,
    ratio_threshold: float,
    ransac_threshold: float,
    minimum_matches: int,
    mask_padding: int,
    minimum_inlier_ratio: float,
) -> pd.DataFrame:
    """Estimate cumulative current-frame-to-reference transforms."""
    if not video_path.is_file():
        raise FileNotFoundError(f"Video not found: {video_path}")

    if not detections_path.is_file():
        raise FileNotFoundError(
            f"Detection CSV not found: {detections_path}"
        )

    detections = pd.read_csv(detections_path)

    required_columns = {
        "frame",
        "timestamp_s",
        "detected",
        "x_min",
        "y_min",
        "x_max",
        "y_max",
    }
    missing = required_columns.difference(detections.columns)

    if missing:
        raise ValueError(
            f"Detection CSV is missing columns: {sorted(missing)}"
        )

    if detections["frame"].duplicated().any():
        raise ValueError("Detection CSV contains duplicate frame rows")

    detection_lookup = detections.set_index("frame")

    capture = cv2.VideoCapture(str(video_path))

    if not capture.isOpened():
        raise RuntimeError(f"Could not open video: {video_path}")

    reported_frame_count = int(
        round(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    )

    if len(detections) != reported_frame_count:
        capture.release()
        raise ValueError(
            f"Detection CSV has {len(detections)} rows, "
            f"but video reports {reported_frame_count} frames"
        )

    success, previous_frame = capture.read()

    if not success:
        capture.release()
        raise RuntimeError(
            f"Could not decode the first frame: {video_path}"
        )

    previous_gray, previous_sx, previous_sy = resize_gray(
        previous_frame,
        max_width,
    )

    previous_row = detection_lookup.loc[0]

    previous_mask = make_feature_mask(
        previous_gray.shape,
        previous_row,
        padding=mask_padding,
        scale_x=previous_sx,
        scale_y=previous_sy,
    )

    orb = cv2.ORB_create(
        nfeatures=feature_count,
        scaleFactor=1.2,
        nlevels=8,
        edgeThreshold=15,
        fastThreshold=10,
    )

    cumulative = np.eye(3, dtype=np.float64)

    rows = [
        {
            "frame": 0,
            "timestamp_s": float(previous_row["timestamp_s"]),
            "camera_transform_valid": 1,
            "camera_pair_valid": 1,
            "camera_match_count": 0,
            "camera_inlier_count": 0,
            "camera_inlier_ratio": 1.0,
            **{
                column: value
                for column, value in zip(
                    HOMOGRAPHY_COLUMNS,
                    cumulative.reshape(-1),
                )
            },
        }
    ]

    frame_index = 1

    while True:
        success, current_frame = capture.read()

        if not success:
            break

        if frame_index not in detection_lookup.index:
            capture.release()
            raise ValueError(
                f"Detection CSV is missing frame {frame_index}"
            )

        current_row = detection_lookup.loc[frame_index]

        current_gray, current_sx, current_sy = resize_gray(
            current_frame,
            max_width,
        )

        current_mask = make_feature_mask(
            current_gray.shape,
            current_row,
            padding=mask_padding,
            scale_x=current_sx,
            scale_y=current_sy,
        )

        (
            pair_homography_small,
            match_count,
            inlier_count,
            inlier_ratio,
        ) = estimate_current_to_previous(
            previous_gray=previous_gray,
            current_gray=current_gray,
            previous_mask=previous_mask,
            current_mask=current_mask,
            orb=orb,
            ratio_threshold=ratio_threshold,
            ransac_threshold=ransac_threshold,
            minimum_matches=minimum_matches,
        )

        pair_valid = (
            pair_homography_small is not None
            and inlier_ratio >= minimum_inlier_ratio
        )

        if pair_valid:
            pair_homography = convert_small_to_original_homography(
                homography_small=pair_homography_small,
                current_scale_x=current_sx,
                current_scale_y=current_sy,
                previous_scale_x=previous_sx,
                previous_scale_y=previous_sy,
            )

            cumulative = cumulative @ pair_homography
            cumulative /= cumulative[2, 2]

            transform_valid = 1
        else:
            # Preserve timing and carry the most recent transform. The row is
            # explicitly marked invalid so downstream code can filter it.
            transform_valid = 0

        rows.append(
            {
                "frame": frame_index,
                "timestamp_s": float(current_row["timestamp_s"]),
                "camera_transform_valid": transform_valid,
                "camera_pair_valid": int(pair_valid),
                "camera_match_count": match_count,
                "camera_inlier_count": inlier_count,
                "camera_inlier_ratio": inlier_ratio,
                **{
                    column: value
                    for column, value in zip(
                        HOMOGRAPHY_COLUMNS,
                        cumulative.reshape(-1),
                    )
                },
            }
        )

        previous_gray = current_gray
        previous_mask = current_mask
        previous_sx = current_sx
        previous_sy = current_sy

        if frame_index % 100 == 0:
            print(
                f"Processed frame {frame_index}/{reported_frame_count - 1}"
            )

        frame_index += 1

    capture.release()

    if frame_index != reported_frame_count:
        raise ValueError(
            f"Decoded {frame_index} frames, "
            f"but video reports {reported_frame_count}"
        )

    table = pd.DataFrame(rows)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(output_path, index=False)

    valid_rate = 100.0 * table["camera_transform_valid"].mean()

    print(f"Frames:                 {len(table)}")
    print(f"Valid pair transforms:  {valid_rate:.2f}%")
    print(f"Output:                 {output_path}")

    return table


def main() -> None:
    parser = argparse.ArgumentParser()

    parser.add_argument("--video", type=Path, required=True)
    parser.add_argument("--detections", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--max-width", type=int, default=960)
    parser.add_argument("--feature-count", type=int, default=3000)
    parser.add_argument("--ratio-threshold", type=float, default=0.75)
    parser.add_argument("--ransac-threshold", type=float, default=3.0)
    parser.add_argument("--minimum-matches", type=int, default=20)
    parser.add_argument("--mask-padding", type=int, default=30)
    parser.add_argument(
        "--minimum-inlier-ratio",
        type=float,
        default=0.30,
    )

    args = parser.parse_args()

    estimate_camera_motion(
        video_path=args.video.expanduser().resolve(),
        detections_path=args.detections.expanduser().resolve(),
        output_path=args.output.expanduser().resolve(),
        max_width=args.max_width,
        feature_count=args.feature_count,
        ratio_threshold=args.ratio_threshold,
        ransac_threshold=args.ransac_threshold,
        minimum_matches=args.minimum_matches,
        mask_padding=args.mask_padding,
        minimum_inlier_ratio=args.minimum_inlier_ratio,
    )


if __name__ == "__main__":
    main()