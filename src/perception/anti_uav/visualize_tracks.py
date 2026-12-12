"""Visualize raw detections, ground truth, and stabilized trajectories."""

from __future__ import annotations

import argparse
from collections import deque
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def finite_box(row: pd.Series, columns: list[str]) -> bool:
    """Return whether all requested box fields are finite."""
    return np.isfinite(
        [row[column] for column in columns]
    ).all()


def integer_point(u: float, v: float) -> tuple[int, int]:
    """Convert a floating-point image position to an OpenCV point."""
    return int(round(u)), int(round(v))


def draw_trail(
    frame: np.ndarray,
    points: deque[tuple[int, int]],
    color: tuple[int, int, int],
) -> None:
    """Draw a finite recent trajectory trail."""
    if len(points) < 2:
        return

    points_array = np.asarray(points, dtype=np.int32).reshape(-1, 1, 2)

    cv2.polylines(
        frame,
        [points_array],
        isClosed=False,
        color=color,
        thickness=2,
        lineType=cv2.LINE_AA,
    )


def create_annotated_video(
    video_path: Path,
    tracks: pd.DataFrame,
    output_path: Path,
    trail_length: int,
) -> None:
    """Overlay detection and ground-truth boxes on the source video."""
    capture = cv2.VideoCapture(str(video_path))

    if not capture.isOpened():
        raise RuntimeError(f"Could not open video: {video_path}")

    frame_count = int(round(capture.get(cv2.CAP_PROP_FRAME_COUNT)))
    fps = float(capture.get(cv2.CAP_PROP_FPS))
    width = int(round(capture.get(cv2.CAP_PROP_FRAME_WIDTH)))
    height = int(round(capture.get(cv2.CAP_PROP_FRAME_HEIGHT)))

    if len(tracks) != frame_count:
        capture.release()
        raise ValueError(
            f"Track CSV has {len(tracks)} rows, "
            f"but video reports {frame_count} frames"
        )

    output_path.parent.mkdir(parents=True, exist_ok=True)

    writer = cv2.VideoWriter(
        str(output_path),
        cv2.VideoWriter_fourcc(*"mp4v"),
        fps,
        (width, height),
    )

    if not writer.isOpened():
        capture.release()
        raise RuntimeError(
            f"Could not create output video: {output_path}"
        )

    detection_trail: deque[tuple[int, int]] = deque(
        maxlen=trail_length
    )
    truth_trail: deque[tuple[int, int]] = deque(
        maxlen=trail_length
    )

    frame_index = 0

    while True:
        success, frame = capture.read()

        if not success:
            break

        row = tracks.iloc[frame_index]

        if int(row["ground_truth_visible"]) == 1 and finite_box(
            row,
            ["gt_x", "gt_y", "gt_width", "gt_height"],
        ):
            gt_x1 = int(round(row["gt_x"]))
            gt_y1 = int(round(row["gt_y"]))
            gt_x2 = int(round(row["gt_x"] + row["gt_width"]))
            gt_y2 = int(round(row["gt_y"] + row["gt_height"]))

            cv2.rectangle(
                frame,
                (gt_x1, gt_y1),
                (gt_x2, gt_y2),
                color=(0, 200, 0),
                thickness=2,
            )

            truth_point = integer_point(
                row["gt_u_raw"],
                row["gt_v_raw"],
            )
            truth_trail.append(truth_point)

            cv2.circle(
                frame,
                truth_point,
                radius=4,
                color=(0, 200, 0),
                thickness=-1,
            )

        if int(row["detected"]) == 1 and finite_box(
            row,
            ["x_min", "y_min", "x_max", "y_max"],
        ):
            x1 = int(round(row["x_min"]))
            y1 = int(round(row["y_min"]))
            x2 = int(round(row["x_max"]))
            y2 = int(round(row["y_max"]))

            cv2.rectangle(
                frame,
                (x1, y1),
                (x2, y2),
                color=(0, 0, 255),
                thickness=2,
            )

            detection_point = integer_point(
                row["u_raw"],
                row["v_raw"],
            )
            detection_trail.append(detection_point)

            cv2.circle(
                frame,
                detection_point,
                radius=4,
                color=(0, 0, 255),
                thickness=-1,
            )

            confidence = float(row["detection_confidence"])
            cv2.putText(
                frame,
                f"YOLO {confidence:.2f}",
                (x1, max(20, y1 - 8)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (0, 0, 255),
                2,
                cv2.LINE_AA,
            )

        draw_trail(
            frame,
            truth_trail,
            color=(0, 200, 0),
        )
        draw_trail(
            frame,
            detection_trail,
            color=(0, 0, 255),
        )

        transform_valid = int(row["camera_transform_valid"])

        cv2.putText(
            frame,
            f"Frame {frame_index}  t={row['timestamp_s']:.2f}s",
            (15, 25),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )
        cv2.putText(
            frame,
            f"Camera transform valid: {transform_valid}",
            (15, 52),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.60,
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )

        writer.write(frame)
        frame_index += 1

    capture.release()
    writer.release()

    if frame_index != frame_count:
        raise ValueError(
            f"Decoded {frame_index} frames, expected {frame_count}"
        )

    print(f"Annotated video: {output_path}")


def create_trajectory_plot(
    tracks: pd.DataFrame,
    output_path: Path,
) -> None:
    """Plot raw and stabilized image-space trajectories."""
    output_path.parent.mkdir(parents=True, exist_ok=True)

    figure, axes = plt.subplots(
        1,
        2,
        figsize=(15, 7),
    )

    detected = tracks["detected"] == 1
    visible = tracks["ground_truth_visible"] == 1
    valid_camera = tracks["camera_transform_valid"] == 1

    axes[0].plot(
        tracks.loc[visible, "gt_u_raw"],
        tracks.loc[visible, "gt_v_raw"],
        color="tab:green",
        linewidth=1.5,
        label="Ground truth",
    )
    axes[0].plot(
        tracks.loc[detected, "u_raw"],
        tracks.loc[detected, "v_raw"],
        color="tab:red",
        linewidth=1.0,
        alpha=0.85,
        label="YOLO detection",
    )
    axes[0].set_title("Raw image-space trajectory")
    axes[0].set_xlabel("u (pixels)")
    axes[0].set_ylabel("v (pixels)")
    axes[0].invert_yaxis()
    axes[0].axis("equal")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend()

    stabilized_detected = detected & valid_camera
    stabilized_visible = visible & valid_camera

    axes[1].plot(
        tracks.loc[stabilized_visible, "gt_u_stabilized"],
        tracks.loc[stabilized_visible, "gt_v_stabilized"],
        color="tab:green",
        linewidth=1.5,
        label="Ground truth",
    )
    axes[1].plot(
        tracks.loc[stabilized_detected, "u_stabilized"],
        tracks.loc[stabilized_detected, "v_stabilized"],
        color="tab:red",
        linewidth=1.0,
        alpha=0.85,
        label="YOLO detection",
    )
    axes[1].set_title("Camera-stabilized trajectory")
    axes[1].set_xlabel("stabilized u (pixels)")
    axes[1].set_ylabel("stabilized v (pixels)")
    axes[1].invert_yaxis()
    axes[1].axis("equal")
    axes[1].grid(True, alpha=0.3)
    axes[1].legend()

    sequence_id = (
        str(tracks["sequence_id"].iloc[0])
        if "sequence_id" in tracks.columns
        else "unknown"
    )

    figure.suptitle(
        f"Anti-UAV trajectory comparison — {sequence_id}",
        fontsize=14,
    )
    figure.tight_layout()
    figure.savefig(
        output_path,
        dpi=180,
        bbox_inches="tight",
    )
    plt.close(figure)

    print(f"Trajectory plot: {output_path}")


def main() -> None:
    parser = argparse.ArgumentParser()

    parser.add_argument("--video", type=Path, required=True)
    parser.add_argument("--tracks", type=Path, required=True)
    parser.add_argument("--output-video", type=Path, default=None)
    parser.add_argument("--output-plot", type=Path, default=None)
    parser.add_argument("--trail-length", type=int, default=60)

    args = parser.parse_args()

    if args.output_video is None and args.output_plot is None:
        raise ValueError(
            "At least one of --output-video or --output-plot is required"
        )

    if args.trail_length <= 0:
        raise ValueError("--trail-length must be positive")

    video_path = args.video.expanduser().resolve()
    tracks_path = args.tracks.expanduser().resolve()

    if not video_path.is_file():
        raise FileNotFoundError(f"Video not found: {video_path}")

    if not tracks_path.is_file():
        raise FileNotFoundError(
            f"Track CSV not found: {tracks_path}"
        )

    tracks = pd.read_csv(tracks_path).sort_values("frame")

    if args.output_video is not None:
        create_annotated_video(
            video_path=video_path,
            tracks=tracks,
            output_path=args.output_video.expanduser().resolve(),
            trail_length=args.trail_length,
        )

    if args.output_plot is not None:
        create_trajectory_plot(
            tracks=tracks,
            output_path=args.output_plot.expanduser().resolve(),
        )


if __name__ == "__main__":
    main()