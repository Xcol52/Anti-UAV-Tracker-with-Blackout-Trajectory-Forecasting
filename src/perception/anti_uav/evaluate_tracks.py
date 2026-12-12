"""Evaluate imported Anti-UAV detections against visible.json labels."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd


def intersection_over_union(
    detection: tuple[float, float, float, float],
    truth: tuple[float, float, float, float],
) -> float:
    """Calculate IoU for two [x, y, width, height] boxes."""
    dx, dy, dw, dh = detection
    tx, ty, tw, th = truth

    if not np.isfinite([dx, dy, dw, dh, tx, ty, tw, th]).all():
        return float("nan")

    if dw <= 0 or dh <= 0 or tw <= 0 or th <= 0:
        return 0.0

    detection_x2 = dx + dw
    detection_y2 = dy + dh
    truth_x2 = tx + tw
    truth_y2 = ty + th

    intersection_x1 = max(dx, tx)
    intersection_y1 = max(dy, ty)
    intersection_x2 = min(detection_x2, truth_x2)
    intersection_y2 = min(detection_y2, truth_y2)

    intersection_width = max(0.0, intersection_x2 - intersection_x1)
    intersection_height = max(0.0, intersection_y2 - intersection_y1)
    intersection_area = intersection_width * intersection_height

    union_area = (
        dw * dh
        + tw * th
        - intersection_area
    )

    return intersection_area / union_area if union_area > 0 else 0.0


def safe_divide(numerator: float, denominator: float) -> float:
    """Return zero when a metric denominator is zero."""
    return numerator / denominator if denominator else 0.0


def evaluate_tracks(
    tracks_path: Path,
    output_summary: Path,
    output_frames: Path | None,
    iou_threshold: float,
) -> dict:
    """Evaluate one canonical track CSV."""
    if not tracks_path.is_file():
        raise FileNotFoundError(
            f"Track CSV does not exist: {tracks_path}"
        )

    tracks = pd.read_csv(tracks_path)

    required = {
        "frame",
        "detected",
        "detection_confidence",
        "u_raw",
        "v_raw",
        "width",
        "height",
        "x_min",
        "y_min",
        "ground_truth_visible",
        "gt_u_raw",
        "gt_v_raw",
        "gt_x",
        "gt_y",
        "gt_width",
        "gt_height",
    }
    missing = required.difference(tracks.columns)

    if missing:
        raise ValueError(
            f"Track CSV is missing columns: {sorted(missing)}"
        )

    if not 0 < iou_threshold <= 1:
        raise ValueError("IoU threshold must be in (0, 1]")

    true_positives = 0
    false_positives = 0
    false_negatives = 0
    true_negatives = 0

    frame_rows = []
    matched_ious = []
    matched_center_errors = []
    all_visible_center_errors = []

    for row in tracks.itertuples(index=False):
        detected = int(row.detected) == 1
        visible = int(row.ground_truth_visible) == 1

        iou = float("nan")
        center_error = float("nan")
        matched = False

        if detected and visible:
            iou = intersection_over_union(
                (
                    float(row.x_min),
                    float(row.y_min),
                    float(row.width),
                    float(row.height),
                ),
                (
                    float(row.gt_x),
                    float(row.gt_y),
                    float(row.gt_width),
                    float(row.gt_height),
                ),
            )

            center_error = float(
                np.hypot(
                    float(row.u_raw) - float(row.gt_u_raw),
                    float(row.v_raw) - float(row.gt_v_raw),
                )
            )
            all_visible_center_errors.append(center_error)

            matched = iou >= iou_threshold

            if matched:
                true_positives += 1
                matched_ious.append(iou)
                matched_center_errors.append(center_error)
            else:
                false_positives += 1
                false_negatives += 1

        elif detected and not visible:
            false_positives += 1

        elif not detected and visible:
            false_negatives += 1

        else:
            true_negatives += 1

        frame_rows.append(
            {
                "frame": int(row.frame),
                "detected": int(detected),
                "ground_truth_visible": int(visible),
                "matched": int(matched),
                "iou": iou,
                "center_error_px": center_error,
                "detection_confidence": (
                    float(row.detection_confidence)
                    if detected
                    else np.nan
                ),
            }
        )

    precision = safe_divide(
        true_positives,
        true_positives + false_positives,
    )
    recall = safe_divide(
        true_positives,
        true_positives + false_negatives,
    )
    f1 = safe_divide(
        2.0 * precision * recall,
        precision + recall,
    )

    summary = {
        "track_csv": str(tracks_path),
        "sequence_id": (
            str(tracks["sequence_id"].iloc[0])
            if "sequence_id" in tracks.columns
            else None
        ),
        "frame_count": int(len(tracks)),
        "iou_threshold": iou_threshold,
        "true_positives": true_positives,
        "false_positives": false_positives,
        "false_negatives": false_negatives,
        "true_negatives": true_negatives,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "mean_matched_iou": (
            float(np.mean(matched_ious))
            if matched_ious
            else None
        ),
        "median_matched_iou": (
            float(np.median(matched_ious))
            if matched_ious
            else None
        ),
        "mean_matched_center_error_px": (
            float(np.mean(matched_center_errors))
            if matched_center_errors
            else None
        ),
        "median_matched_center_error_px": (
            float(np.median(matched_center_errors))
            if matched_center_errors
            else None
        ),
        "mean_center_error_for_detected_visible_frames_px": (
            float(np.mean(all_visible_center_errors))
            if all_visible_center_errors
            else None
        ),
        "detection_coverage": float(tracks["detected"].mean()),
        "ground_truth_visibility_rate": float(
            tracks["ground_truth_visible"].mean()
        ),
        "camera_transform_valid_rate": (
            float(tracks["camera_transform_valid"].mean())
            if "camera_transform_valid" in tracks.columns
            else None
        ),
    }

    output_summary.parent.mkdir(parents=True, exist_ok=True)

    with output_summary.open("w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2)

    if output_frames is not None:
        output_frames.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(frame_rows).to_csv(
            output_frames,
            index=False,
        )

    print(json.dumps(summary, indent=2))
    print(f"Summary: {output_summary}")

    if output_frames is not None:
        print(f"Per-frame results: {output_frames}")

    return summary


def main() -> None:
    parser = argparse.ArgumentParser()

    parser.add_argument("--tracks", type=Path, required=True)
    parser.add_argument("--output-summary", type=Path, required=True)
    parser.add_argument("--output-frames", type=Path, default=None)
    parser.add_argument("--iou-threshold", type=float, default=0.5)

    args = parser.parse_args()

    evaluate_tracks(
        tracks_path=args.tracks.expanduser().resolve(),
        output_summary=args.output_summary.expanduser().resolve(),
        output_frames=(
            args.output_frames.expanduser().resolve()
            if args.output_frames is not None
            else None
        ),
        iou_threshold=args.iou_threshold,
    )


if __name__ == "__main__":
    main()