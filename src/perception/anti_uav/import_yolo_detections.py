"""Import YOLO text detections into a complete per-frame trajectory CSV."""

from __future__ import annotations

import argparse
import re
from pathlib import Path

import numpy as np
import pandas as pd

from src.perception.anti_uav.annotations import probe_video


def parse_label_file(
    path: Path,
    class_id: int,
) -> list[dict[str, float]]:
    """
    Parse a YOLO label file.

    Expected rows:
        class x_center_norm y_center_norm width_norm height_norm confidence
    """
    detections: list[dict[str, float]] = []

    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            values = line.strip().split()

            if not values:
                continue

            if len(values) < 6:
                raise ValueError(
                    f"{path}:{line_number}: expected six values "
                    "because inference was run with --save-conf"
                )

            try:
                detected_class = int(float(values[0]))
                u_norm = float(values[1])
                v_norm = float(values[2])
                width_norm = float(values[3])
                height_norm = float(values[4])
                confidence = float(values[5])
            except ValueError as exc:
                raise ValueError(
                    f"{path}:{line_number}: invalid YOLO label row"
                ) from exc

            numeric = np.asarray(
                [
                    u_norm,
                    v_norm,
                    width_norm,
                    height_norm,
                    confidence,
                ],
                dtype=np.float64,
            )

            if not np.isfinite(numeric).all():
                raise ValueError(
                    f"{path}:{line_number}: non-finite label value"
                )

            if detected_class != class_id:
                continue

            if width_norm <= 0 or height_norm <= 0:
                raise ValueError(
                    f"{path}:{line_number}: box dimensions must be positive"
                )

            if confidence < 0 or confidence > 1:
                raise ValueError(
                    f"{path}:{line_number}: confidence must be in [0, 1]"
                )

            detections.append(
                {
                    "class_id": detected_class,
                    "u_norm": u_norm,
                    "v_norm": v_norm,
                    "width_norm": width_norm,
                    "height_norm": height_norm,
                    "confidence": confidence,
                }
            )

    return detections


def discover_frame_labels(
    labels_dir: Path,
    video_stem: str,
) -> dict[int, Path]:
    """Find video-frame YOLO files and return suffix-to-path mappings."""
    if not labels_dir.is_dir():
        raise FileNotFoundError(
            f"YOLO labels directory does not exist: {labels_dir}"
        )

    pattern = re.compile(
        rf"^{re.escape(video_stem)}(?:_(\d+))?$",
        flags=re.IGNORECASE,
    )

    found: dict[int, Path] = {}

    for path in sorted(labels_dir.glob("*.txt")):
        match = pattern.fullmatch(path.stem)

        if match is None:
            continue

        suffix_text = match.group(1)
        suffix = 0 if suffix_text is None else int(suffix_text)

        if suffix in found:
            raise ValueError(
                f"Duplicate YOLO label index {suffix}: "
                f"{found[suffix]} and {path}"
            )

        found[suffix] = path

    if not found:
        raise FileNotFoundError(
            f"No YOLO labels matching {video_stem}_*.txt "
            f"were found in {labels_dir}"
        )

    return found


def determine_index_base(
    indexes: list[int],
    frame_count: int,
    requested: str,
) -> int:
    """Determine whether YOLO frame suffixes are zero- or one-based."""
    if requested == "0":
        return 0

    if requested == "1":
        return 1

    if requested != "auto":
        raise ValueError(
            "label index base must be 'auto', '0', or '1'"
        )

    if 0 in indexes:
        return 0

    if frame_count in indexes:
        return 1

    # Standard YOLOv5 video label names are typically one-based.
    if indexes and min(indexes) >= 1:
        return 1

    raise ValueError(
        "Could not determine YOLO frame index base automatically. "
        "Pass --label-index-base 0 or --label-index-base 1."
    )


def import_detections(
    video_path: Path,
    labels_dir: Path,
    output_path: Path,
    sequence_id: str,
    split: str,
    class_id: int,
    label_index_base: str,
) -> pd.DataFrame:
    """Create one detection row for every video frame."""
    metadata = probe_video(video_path)
    label_files = discover_frame_labels(
        labels_dir,
        video_path.stem,
    )

    index_base = determine_index_base(
        sorted(label_files),
        metadata.frame_count,
        label_index_base,
    )

    detections_by_frame: dict[int, dict[str, float]] = {}

    for suffix, path in label_files.items():
        frame_index = suffix - index_base

        if frame_index < 0 or frame_index >= metadata.frame_count:
            raise IndexError(
                f"Label {path} maps to invalid frame {frame_index}; "
                f"video contains {metadata.frame_count} frames"
            )

        detections = parse_label_file(path, class_id=class_id)

        if not detections:
            continue

        # The dataset contains one tracked UAV. Retain the highest-confidence
        # class-0 detection if YOLO returned multiple boxes.
        best = max(
            detections,
            key=lambda item: item["confidence"],
        )

        detections_by_frame[frame_index] = best

    rows = []

    for frame_index in range(metadata.frame_count):
        timestamp_s = frame_index / metadata.fps
        detection = detections_by_frame.get(frame_index)

        if detection is None:
            rows.append(
                {
                    "sequence_id": sequence_id,
                    "split": split,
                    "frame": frame_index,
                    "timestamp_s": timestamp_s,
                    "timestamp_source": "frame_index_over_container_fps",
                    "fps": metadata.fps,
                    "image_width": metadata.width,
                    "image_height": metadata.height,
                    "detected": 0,
                    "class_id": np.nan,
                    "detection_confidence": np.nan,
                    "u_raw": np.nan,
                    "v_raw": np.nan,
                    "width": np.nan,
                    "height": np.nan,
                    "x_min": np.nan,
                    "y_min": np.nan,
                    "x_max": np.nan,
                    "y_max": np.nan,
                }
            )
            continue

        u_raw = detection["u_norm"] * metadata.width
        v_raw = detection["v_norm"] * metadata.height
        width = detection["width_norm"] * metadata.width
        height = detection["height_norm"] * metadata.height

        x_min = u_raw - width / 2.0
        y_min = v_raw - height / 2.0
        x_max = u_raw + width / 2.0
        y_max = v_raw + height / 2.0

        rows.append(
            {
                "sequence_id": sequence_id,
                "split": split,
                "frame": frame_index,
                "timestamp_s": timestamp_s,
                "timestamp_source": "frame_index_over_container_fps",
                "fps": metadata.fps,
                "image_width": metadata.width,
                "image_height": metadata.height,
                "detected": 1,
                "class_id": int(detection["class_id"]),
                "detection_confidence": detection["confidence"],
                "u_raw": u_raw,
                "v_raw": v_raw,
                "width": width,
                "height": height,
                "x_min": x_min,
                "y_min": y_min,
                "x_max": x_max,
                "y_max": y_max,
            }
        )

    table = pd.DataFrame(rows)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(output_path, index=False)

    print(f"Video:              {video_path}")
    print(f"Frames:             {metadata.frame_count}")
    print(f"FPS:                {metadata.fps:.6f}")
    print(f"YOLO index base:    {index_base}")
    print(f"Frames detected:    {int(table['detected'].sum())}")
    print(
        f"Detection coverage: "
        f"{100.0 * table['detected'].mean():.2f}%"
    )
    print(f"Output:             {output_path}")

    return table


def main() -> None:
    parser = argparse.ArgumentParser()

    parser.add_argument("--video", type=Path, required=True)
    parser.add_argument("--labels-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--sequence-id", required=True)
    parser.add_argument(
        "--split",
        choices=("train", "val", "test"),
        required=True,
    )
    parser.add_argument("--class-id", type=int, default=0)
    parser.add_argument(
        "--label-index-base",
        choices=("auto", "0", "1"),
        default="auto",
    )

    args = parser.parse_args()

    import_detections(
        video_path=args.video.expanduser().resolve(),
        labels_dir=args.labels_dir.expanduser().resolve(),
        output_path=args.output.expanduser().resolve(),
        sequence_id=args.sequence_id,
        split=args.split,
        class_id=args.class_id,
        label_index_base=args.label_index_base,
    )


if __name__ == "__main__":
    main()