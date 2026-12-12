"""Parse and validate Anti-UAV videos and frame-level annotations."""

from __future__ import annotations

import json
import warnings
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import pandas as pd


VALID_SPLITS = ("train", "val", "test")
VALID_MODALITIES = ("visible", "infrared")


@dataclass(frozen=True)
class VideoMetadata:
    """Metadata read from one Anti-UAV MP4 file."""

    path: Path
    frame_count: int
    fps: float
    width: int
    height: int
    duration_s: float


@dataclass(frozen=True)
class AntiUAVAnnotation:
    """Validated Anti-UAV frame annotations."""

    path: Path
    exist: np.ndarray
    rectangles: np.ndarray
    corrected_invalid_visible_frames: tuple[int, ...] = ()

    @property
    def frame_count(self) -> int:
        return int(len(self.exist))

    @property
    def correction_count(self) -> int:
        return len(self.corrected_invalid_visible_frames)


def resolve_sequence_files(
    dataset_root: str | Path,
    split: str,
    sequence_id: str,
    modality: str = "visible",
) -> tuple[Path, Path]:
    """Resolve one sequence's MP4 and JSON paths."""
    dataset_root = Path(dataset_root).expanduser().resolve()

    if split not in VALID_SPLITS:
        raise ValueError(
            f"split must be one of {VALID_SPLITS}, got {split!r}"
        )

    if modality not in VALID_MODALITIES:
        raise ValueError(
            f"modality must be one of {VALID_MODALITIES}, "
            f"got {modality!r}"
        )

    sequence_dir = dataset_root / split / sequence_id

    if not sequence_dir.is_dir():
        raise FileNotFoundError(
            f"Sequence directory does not exist: {sequence_dir}"
        )

    video_path = sequence_dir / f"{modality}.mp4"
    annotation_path = sequence_dir / f"{modality}.json"

    if not video_path.is_file():
        raise FileNotFoundError(
            f"Sequence video does not exist: {video_path}"
        )

    if not annotation_path.is_file():
        raise FileNotFoundError(
            f"Sequence annotation does not exist: {annotation_path}"
        )

    return video_path, annotation_path


def probe_video(path: str | Path) -> VideoMetadata:
    """Read video metadata with OpenCV."""
    path = Path(path).expanduser().resolve()

    if not path.is_file():
        raise FileNotFoundError(f"Video does not exist: {path}")

    capture = cv2.VideoCapture(str(path))

    if not capture.isOpened():
        raise RuntimeError(f"OpenCV could not open video: {path}")

    frame_count = int(round(capture.get(cv2.CAP_PROP_FRAME_COUNT)))
    fps = float(capture.get(cv2.CAP_PROP_FPS))
    width = int(round(capture.get(cv2.CAP_PROP_FRAME_WIDTH)))
    height = int(round(capture.get(cv2.CAP_PROP_FRAME_HEIGHT)))

    capture.release()

    if frame_count <= 0:
        raise ValueError(
            f"Video reports an invalid frame count: {frame_count}"
        )

    if not np.isfinite(fps) or fps <= 0:
        raise ValueError(f"Video reports an invalid FPS value: {fps}")

    if width <= 0 or height <= 0:
        raise ValueError(
            f"Video reports invalid dimensions: {width}x{height}"
        )

    return VideoMetadata(
        path=path,
        frame_count=frame_count,
        fps=fps,
        width=width,
        height=height,
        duration_s=frame_count / fps,
    )


def load_annotation(path: str | Path) -> AntiUAVAnnotation:
    """
    Load and validate an Anti-UAV visible.json or infrared.json.

    Anti-UAV can represent an absent target with an empty rectangle. If a
    frame is marked visible but has an empty rectangle or non-positive width
    or height, the frame is corrected to absent and its rectangle is replaced
    with [0, 0, 0, 0].

    Corrected frame indexes are retained in the returned annotation object.
    """
    path = Path(path).expanduser().resolve()

    if not path.is_file():
        raise FileNotFoundError(
            f"Annotation file does not exist: {path}"
        )

    with path.open("r", encoding="utf-8") as handle:
        document = json.load(handle)

    if not isinstance(document, dict):
        raise TypeError(
            f"Annotation root must be an object: {path}"
        )

    missing = {"exist", "gt_rect"}.difference(document)

    if missing:
        raise KeyError(
            f"Annotation {path} is missing keys: {sorted(missing)}"
        )

    try:
        exist = np.asarray(
            document["exist"],
            dtype=np.int8,
        ).copy()
    except (TypeError, ValueError) as exc:
        raise ValueError(
            f"Annotation exist contains invalid values: {path}"
        ) from exc
    rectangles_raw = document["gt_rect"]

    if not isinstance(rectangles_raw, list):
        raise TypeError(
            f"Annotation gt_rect must be an array: {path}"
        )

    if exist.ndim != 1:
        raise ValueError(
            f"Annotation exist must be one-dimensional: {path}"
        )

    if len(exist) != len(rectangles_raw):
        raise ValueError(
            f"Annotation length mismatch: exist={len(exist)}, "
            f"gt_rect={len(rectangles_raw)}: {path}"
        )

    if len(exist) == 0:
        raise ValueError(
            f"Annotation contains no frames: {path}"
        )

    if not np.isin(exist, [0, 1]).all():
        invalid_values = sorted(
            set(exist.tolist()).difference({0, 1})
        )
        raise ValueError(
            f"Annotation contains invalid exist values "
            f"{invalid_values}: {path}"
        )

    rectangles: list[list[float]] = []
    empty_rectangles = np.zeros(
        len(rectangles_raw),
        dtype=bool,
    )

    for frame_index, rectangle in enumerate(rectangles_raw):
        if not isinstance(rectangle, (list, tuple)):
            raise TypeError(
                f"Annotation gt_rect[{frame_index}] must be an array: "
                f"{path}"
            )

        if len(rectangle) == 0:
            rectangles.append([0.0, 0.0, 0.0, 0.0])
            empty_rectangles[frame_index] = True
            continue

        if len(rectangle) != 4:
            raise ValueError(
                f"Annotation gt_rect[{frame_index}] must be empty or "
                f"contain [x, y, width, height], got "
                f"{len(rectangle)} values: {path}"
            )

        try:
            numeric_rectangle = [
                float(value)
                for value in rectangle
            ]
        except (TypeError, ValueError) as exc:
            raise ValueError(
                f"Annotation gt_rect[{frame_index}] contains "
                f"non-numeric values: {path}"
            ) from exc

        rectangles.append(numeric_rectangle)

    rectangles_array = np.asarray(
        rectangles,
        dtype=np.float64,
    )

    if (
        rectangles_array.ndim != 2
        or rectangles_array.shape != (len(exist), 4)
    ):
        raise ValueError(
            f"Annotation gt_rect must have shape "
            f"[{len(exist)}, 4], got "
            f"{rectangles_array.shape}: {path}"
        )

    if not np.isfinite(rectangles_array).all():
        invalid_frames = np.flatnonzero(
            ~np.isfinite(rectangles_array).all(axis=1)
        ).tolist()
        raise ValueError(
            f"Annotation contains non-finite rectangles on frames "
            f"{invalid_frames[:10]}: {path}"
        )

    visible = exist == 1
    non_positive_dimensions = (
        (rectangles_array[:, 2] <= 0)
        | (rectangles_array[:, 3] <= 0)
    )
    invalid_visible_rectangles = (
        visible
        & (
            empty_rectangles
            | non_positive_dimensions
        )
    )
    corrected_frames = tuple(
        int(frame_index)
        for frame_index in np.flatnonzero(
            invalid_visible_rectangles
        )
    )

    if corrected_frames:
        corrected_indices = np.asarray(
            corrected_frames,
            dtype=np.int64,
        )
        exist[corrected_indices] = 0
        rectangles_array[corrected_indices] = [0.0, 0.0, 0.0, 0.0]
        warnings.warn(
            f"Corrected {len(corrected_frames)} invalid visible "
            f"rectangle(s) in {path}. "
            f"First corrected frames: "
            f"{list(corrected_frames[:10])}",
            RuntimeWarning,
            stacklevel=2,
        )

    absent_empty = (exist == 0) & empty_rectangles
    rectangles_array[absent_empty] = [0.0, 0.0, 0.0, 0.0]

    remaining_visible_boxes = rectangles_array[exist == 1]
    if (
        len(remaining_visible_boxes)
        and np.any(remaining_visible_boxes[:, 2:] <= 0)
    ):
        raise RuntimeError(
            f"Internal annotation normalization failure: {path}"
        )

    return AntiUAVAnnotation(
        path=path,
        exist=exist,
        rectangles=rectangles_array,
        corrected_invalid_visible_frames=corrected_frames,
    )


def validate_video_annotation_alignment(
    metadata: VideoMetadata,
    annotation: AntiUAVAnnotation,
) -> None:
    """Require video and annotation frame counts to agree."""
    if metadata.frame_count != annotation.frame_count:
        raise ValueError(
            "Video/annotation frame-count mismatch: "
            f"video={metadata.frame_count}, "
            f"annotation={annotation.frame_count}, "
            f"video_path={metadata.path}, "
            f"annotation_path={annotation.path}"
        )


def annotation_dataframe(
    annotation: AntiUAVAnnotation,
    metadata: VideoMetadata,
) -> pd.DataFrame:
    """Convert annotations into one canonical row per frame."""
    validate_video_annotation_alignment(metadata, annotation)

    frame = np.arange(metadata.frame_count, dtype=np.int64)
    timestamp_s = frame.astype(np.float64) / metadata.fps

    x = annotation.rectangles[:, 0]
    y = annotation.rectangles[:, 1]
    width = annotation.rectangles[:, 2]
    height = annotation.rectangles[:, 3]
    visible = annotation.exist.astype(np.int8)

    u_center = x + width / 2.0
    v_center = y + height / 2.0

    absent = visible == 0

    x = x.astype(np.float64)
    y = y.astype(np.float64)
    width = width.astype(np.float64)
    height = height.astype(np.float64)
    u_center = u_center.astype(np.float64)
    v_center = v_center.astype(np.float64)

    x[absent] = np.nan
    y[absent] = np.nan
    width[absent] = np.nan
    height[absent] = np.nan
    u_center[absent] = np.nan
    v_center[absent] = np.nan

    return pd.DataFrame(
        {
            "frame": frame,
            "timestamp_s": timestamp_s,
            "ground_truth_visible": visible,
            "gt_x": x,
            "gt_y": y,
            "gt_width": width,
            "gt_height": height,
            "gt_u_raw": u_center,
            "gt_v_raw": v_center,
        }
    )