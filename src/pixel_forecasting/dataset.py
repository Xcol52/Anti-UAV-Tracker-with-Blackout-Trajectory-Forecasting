"""Anti-UAV 2D image-trajectory loading and causal window generation."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Literal, Sequence

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

from src.perception.anti_uav.annotations import (
    annotation_dataframe,
    load_annotation,
    probe_video,
)


ContextSource = Literal["ground_truth", "detections"]
VALID_SPLITS = ("train", "val", "test")


@dataclass(frozen=True)
class PixelWindowSpec:
    """Sampling and window configuration for image-space forecasting."""

    sample_hz: float = 20.0
    context_seconds: float = 3.0
    horizon_seconds: float = 3.0
    stride_seconds: float = 0.5

    def __post_init__(self) -> None:
        for name, value in (
            ("sample_hz", self.sample_hz),
            ("context_seconds", self.context_seconds),
            ("horizon_seconds", self.horizon_seconds),
            ("stride_seconds", self.stride_seconds),
        ):
            if not np.isfinite(value) or value <= 0:
                raise ValueError(
                    f"{name} must be finite and positive, got {value}"
                )

    @property
    def context_steps(self) -> int:
        return self._seconds_to_steps(
            self.context_seconds,
            "context_seconds",
        )

    @property
    def horizon_steps(self) -> int:
        return self._seconds_to_steps(
            self.horizon_seconds,
            "horizon_seconds",
        )

    @property
    def stride_steps(self) -> int:
        return self._seconds_to_steps(
            self.stride_seconds,
            "stride_seconds",
        )

    def _seconds_to_steps(
        self,
        seconds: float,
        field_name: str,
    ) -> int:
        exact = seconds * self.sample_hz
        rounded = int(round(exact))

        if rounded <= 0:
            raise ValueError(
                f"{field_name} produces no samples: "
                f"{seconds} seconds at {self.sample_hz} Hz"
            )

        if not np.isclose(exact, rounded, atol=1e-6):
            raise ValueError(
                f"{field_name} must produce an integer number of samples; "
                f"got {exact}"
            )

        return rounded


@dataclass(frozen=True)
class PixelSequence:
    """One Anti-UAV video represented in normalized image coordinates."""

    sequence_id: str
    split: str
    video_path: Path
    annotation_path: Path
    fps: float
    image_width: int
    image_height: int
    timestamps_s: np.ndarray
    observed_uv: np.ndarray
    target_uv: np.ndarray
    observed_mask: np.ndarray
    target_visible: np.ndarray
    confidence: np.ndarray
    context_source: str

    @property
    def frame_count(self) -> int:
        return int(len(self.timestamps_s))

    def validate(self) -> None:
        frame_count = self.frame_count

        if frame_count <= 0:
            raise ValueError(
                f"Sequence {self.sequence_id} contains no frames"
            )

        expected_vector = (frame_count,)
        expected_points = (frame_count, 2)

        if self.observed_uv.shape != expected_points:
            raise ValueError(
                f"{self.sequence_id}: observed_uv has shape "
                f"{self.observed_uv.shape}, expected {expected_points}"
            )

        if self.target_uv.shape != expected_points:
            raise ValueError(
                f"{self.sequence_id}: target_uv has shape "
                f"{self.target_uv.shape}, expected {expected_points}"
            )

        for name, values in (
            ("observed_mask", self.observed_mask),
            ("target_visible", self.target_visible),
            ("confidence", self.confidence),
            ("timestamps_s", self.timestamps_s),
        ):
            if values.shape != expected_vector:
                raise ValueError(
                    f"{self.sequence_id}: {name} has shape "
                    f"{values.shape}, expected {expected_vector}"
                )

        if self.image_width <= 0 or self.image_height <= 0:
            raise ValueError(
                f"{self.sequence_id}: invalid image dimensions "
                f"{self.image_width}x{self.image_height}"
            )

        if not np.isfinite(self.timestamps_s).all():
            raise ValueError(
                f"{self.sequence_id}: timestamps contain "
                "non-finite values"
            )

        if np.any(np.diff(self.timestamps_s) <= 0):
            raise ValueError(
                f"{self.sequence_id}: timestamps are not "
                "strictly increasing"
            )

        observed_rows = self.observed_mask.astype(bool)

        if observed_rows.any():
            if not np.isfinite(
                self.observed_uv[observed_rows]
            ).all():
                raise ValueError(
                    f"{self.sequence_id}: observed coordinates "
                    "contain non-finite values on observed frames"
                )

        visible_rows = self.target_visible.astype(bool)

        if visible_rows.any():
            if not np.isfinite(
                self.target_uv[visible_rows]
            ).all():
                raise ValueError(
                    f"{self.sequence_id}: target coordinates "
                    "contain non-finite values on visible frames"
                )


def _validate_frame_table(
    table: pd.DataFrame,
    sequence_id: str,
    frame_count: int,
) -> pd.DataFrame:
    if "frame" not in table.columns:
        raise ValueError(
            f"{sequence_id}: tracks.csv has no frame column"
        )

    if table["frame"].duplicated().any():
        raise ValueError(
            f"{sequence_id}: tracks.csv contains duplicate frames"
        )

    table = table.sort_values("frame").reset_index(drop=True)

    expected = np.arange(frame_count, dtype=np.int64)
    actual = table["frame"].to_numpy(dtype=np.int64)

    if not np.array_equal(actual, expected):
        raise ValueError(
            f"{sequence_id}: tracks.csv must contain exactly one "
            f"row for frames 0 through {frame_count - 1}"
        )

    return table


def _load_detector_observations(
    tracks_path: Path,
    sequence_id: str,
    frame_count: int,
    image_width: int,
    image_height: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if not tracks_path.is_file():
        raise FileNotFoundError(
            f"Detector tracks do not exist for {sequence_id}: "
            f"{tracks_path}"
        )

    table = pd.read_csv(tracks_path)
    table = _validate_frame_table(
        table,
        sequence_id,
        frame_count,
    )

    required = {
        "detected",
        "detection_confidence",
        "u_raw",
        "v_raw",
    }
    missing = required.difference(table.columns)

    if missing:
        raise ValueError(
            f"{sequence_id}: tracks.csv is missing columns "
            f"{sorted(missing)}"
        )

    observed_mask = (
        table["detected"].fillna(0).to_numpy(dtype=np.int8) == 1
    )

    u = table["u_raw"].to_numpy(dtype=np.float64)
    v = table["v_raw"].to_numpy(dtype=np.float64)

    observed_uv = np.column_stack(
        (
            u / float(image_width),
            v / float(image_height),
        )
    )

    confidence = (
        table["detection_confidence"]
        .fillna(0.0)
        .to_numpy(dtype=np.float64)
    )

    confidence = np.clip(confidence, 0.0, 1.0)

    observed_uv[~observed_mask] = np.nan
    confidence[~observed_mask] = 0.0

    return (
        observed_uv,
        observed_mask.astype(np.int8),
        confidence,
    )


def load_pixel_sequences(
    dataset_root: str | Path,
    split: str,
    spec: PixelWindowSpec,
    context_source: ContextSource = "ground_truth",
    tracks_root: str | Path | None = None,
    sequence_ids: Sequence[str] | None = None,
    fps_tolerance: float = 0.01,
) -> list[PixelSequence]:
    """
    Load complete Anti-UAV sequences.

    Ground-truth centers are always used as future targets. The context can
    use either ground-truth centers or detector-generated raw centers.
    """
    dataset_root = Path(dataset_root).expanduser().resolve()

    if split not in VALID_SPLITS:
        raise ValueError(
            f"split must be one of {VALID_SPLITS}, got {split!r}"
        )

    if context_source not in ("ground_truth", "detections"):
        raise ValueError(
            "context_source must be 'ground_truth' or 'detections'"
        )

    split_root = dataset_root / split

    if not split_root.is_dir():
        raise FileNotFoundError(
            f"Anti-UAV split directory does not exist: {split_root}"
        )

    selected_ids = (
        set(sequence_ids)
        if sequence_ids is not None
        else None
    )

    tracks_root_path = (
        Path(tracks_root).expanduser().resolve()
        if tracks_root is not None
        else None
    )

    if context_source == "detections" and tracks_root_path is None:
        raise ValueError(
            "tracks_root is required when context_source='detections'"
        )

    sequence_directories = sorted(
        path
        for path in split_root.iterdir()
        if path.is_dir()
        and (
            selected_ids is None
            or path.name in selected_ids
        )
    )

    if not sequence_directories:
        raise ValueError(
            f"No sequences selected from {split_root}"
        )

    if selected_ids is not None:
        discovered = {path.name for path in sequence_directories}
        missing_ids = selected_ids.difference(discovered)

        if missing_ids:
            raise FileNotFoundError(
                f"Requested sequence IDs were not found in {split}: "
                f"{sorted(missing_ids)}"
            )

    sequences: list[PixelSequence] = []
    corrected_annotation_frame_count = 0
    corrected_annotation_sequence_count = 0

    for sequence_dir in sequence_directories:
        sequence_id = sequence_dir.name
        video_path = sequence_dir / "visible.mp4"
        annotation_path = sequence_dir / "visible.json"

        if not video_path.is_file():
            raise FileNotFoundError(
                f"Visible video not found: {video_path}"
            )

        if not annotation_path.is_file():
            raise FileNotFoundError(
                f"Visible annotation not found: {annotation_path}"
            )

        metadata = probe_video(video_path)
        annotation = load_annotation(annotation_path)
        if annotation.correction_count > 0:
            corrected_annotation_sequence_count += 1
            corrected_annotation_frame_count += (
                annotation.correction_count
            )

            print(
                f"Annotation correction: split={split}, "
                f"sequence={sequence_id}, "
                f"corrected_frames={annotation.correction_count}, "
                f"first_frames="
                f"{list(annotation.corrected_invalid_visible_frames[:10])}"
            )
        truth = annotation_dataframe(
            annotation,
            metadata,
        )

        if not np.isclose(
            metadata.fps,
            spec.sample_hz,
            atol=fps_tolerance,
        ):
            raise ValueError(
                f"{sequence_id}: video FPS is {metadata.fps}, "
                f"but the model expects {spec.sample_hz}. "
                "Resampling has not been enabled for image tracks."
            )

        target_visible = (
            truth["ground_truth_visible"]
            .to_numpy(dtype=np.int8)
            == 1
        )

        target_uv = np.column_stack(
            (
                truth["gt_u_raw"].to_numpy(dtype=np.float64)
                / float(metadata.width),
                truth["gt_v_raw"].to_numpy(dtype=np.float64)
                / float(metadata.height),
            )
        )

        target_uv[~target_visible] = np.nan

        if context_source == "ground_truth":
            observed_uv = target_uv.copy()
            observed_mask = target_visible.astype(np.int8)
            confidence = target_visible.astype(np.float64)

        else:
            tracks_path = (
                tracks_root_path
                / sequence_id
                / "tracks.csv"
            )

            (
                observed_uv,
                observed_mask,
                confidence,
            ) = _load_detector_observations(
                tracks_path=tracks_path,
                sequence_id=sequence_id,
                frame_count=metadata.frame_count,
                image_width=metadata.width,
                image_height=metadata.height,
            )

        timestamps_s = (
            np.arange(
                metadata.frame_count,
                dtype=np.float64,
            )
            / metadata.fps
        )

        sequence = PixelSequence(
            sequence_id=sequence_id,
            split=split,
            video_path=video_path,
            annotation_path=annotation_path,
            fps=metadata.fps,
            image_width=metadata.width,
            image_height=metadata.height,
            timestamps_s=timestamps_s,
            observed_uv=observed_uv,
            target_uv=target_uv,
            observed_mask=observed_mask,
            target_visible=target_visible.astype(np.int8),
            confidence=confidence,
            context_source=context_source,
        )
        sequence.validate()
        sequences.append(sequence)

    print(
        f"Loaded Anti-UAV split={split}: "
        f"sequences={len(sequences)}, "
        f"sequences_with_annotation_corrections="
        f"{corrected_annotation_sequence_count}, "
        f"corrected_annotation_frames="
        f"{corrected_annotation_frame_count}"
    )

    return sequences


def _interpolate_context(
    coordinates: np.ndarray,
    observed_mask: np.ndarray,
) -> np.ndarray:
    """
    Fill missing context coordinates using only samples inside the context.

    All samples are before the blackout boundary, so no hidden future target
    information is used.
    """
    coordinates = np.asarray(
        coordinates,
        dtype=np.float64,
    )
    observed_mask = np.asarray(
        observed_mask,
        dtype=bool,
    )

    if coordinates.ndim != 2 or coordinates.shape[1] != 2:
        raise ValueError(
            f"Context coordinates must have shape [time, 2], "
            f"got {coordinates.shape}"
        )

    valid = (
        observed_mask
        & np.isfinite(coordinates).all(axis=1)
    )

    valid_indexes = np.flatnonzero(valid)

    if len(valid_indexes) == 0:
        raise ValueError(
            "Cannot interpolate a context with no valid observations"
        )

    sample_indexes = np.arange(
        len(coordinates),
        dtype=np.float64,
    )

    filled = np.empty_like(
        coordinates,
        dtype=np.float64,
    )

    for axis in range(2):
        filled[:, axis] = np.interp(
            sample_indexes,
            valid_indexes.astype(np.float64),
            coordinates[valid_indexes, axis],
        )

    return filled


class PixelTrajectoryWindowDataset(Dataset):
    """
    Generate causal three-second context and future image-track windows.

    Input features per context sample:

    0. Relative normalized u
    1. Relative normalized v
    2. Detection confidence
    3. Observation-validity mask

    Output targets contain relative normalized u and v only.
    """

    def __init__(
        self,
        sequences: Sequence[PixelSequence],
        spec: PixelWindowSpec,
        minimum_context_observed_fraction: float = 0.90,
        context_noise_std: float = 0.0,
        context_dropout_probability: float = 0.0,
        random_seed: int = 2026,
    ) -> None:
        if not sequences:
            raise ValueError(
                "PixelTrajectoryWindowDataset requires sequences"
            )

        if not 0 < minimum_context_observed_fraction <= 1:
            raise ValueError(
                "minimum_context_observed_fraction must be in (0, 1]"
            )

        if context_noise_std < 0:
            raise ValueError(
                "context_noise_std cannot be negative"
            )

        if not 0 <= context_dropout_probability < 1:
            raise ValueError(
                "context_dropout_probability must be in [0, 1)"
            )

        self.sequences = list(sequences)
        self.spec = spec
        self.minimum_context_observed_fraction = (
            minimum_context_observed_fraction
        )
        self.context_noise_std = context_noise_std
        self.context_dropout_probability = (
            context_dropout_probability
        )
        self.random_seed = int(random_seed)

        self.windows: list[tuple[int, int, int]] = []

        total_steps = (
            spec.context_steps
            + spec.horizon_steps
        )

        for sequence_index, sequence in enumerate(
            self.sequences
        ):
            local_window_index = 0

            maximum_start = (
                sequence.frame_count
                - total_steps
            )

            if maximum_start < 0:
                continue

            for start in range(
                0,
                maximum_start + 1,
                spec.stride_steps,
            ):
                context_end = (
                    start
                    + spec.context_steps
                )
                target_end = (
                    context_end
                    + spec.horizon_steps
                )

                context_mask = sequence.observed_mask[
                    start:context_end
                ].astype(bool)

                observed_fraction = float(
                    context_mask.mean()
                )

                if (
                    observed_fraction
                    < minimum_context_observed_fraction
                ):
                    continue

                target_visible = sequence.target_visible[
                    context_end:target_end
                ].astype(bool)

                # The hidden future must be completely labeled to provide
                # a valid training/evaluation target.
                if not target_visible.all():
                    continue

                target = sequence.target_uv[
                    context_end:target_end
                ]

                if not np.isfinite(target).all():
                    continue

                self.windows.append(
                    (
                        sequence_index,
                        start,
                        local_window_index,
                    )
                )
                local_window_index += 1

        if not self.windows:
            raise ValueError(
                "No valid forecast windows were generated"
            )

    def __len__(self) -> int:
        return len(self.windows)

    def _augment_context(
        self,
        coordinates: np.ndarray,
        mask: np.ndarray,
        confidence: np.ndarray,
        item_index: int,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        coordinates = coordinates.copy()
        mask = mask.astype(bool).copy()
        confidence = confidence.copy()

        if (
            self.context_dropout_probability > 0
            or self.context_noise_std > 0
        ):
            rng = np.random.default_rng(
                self.random_seed
                + item_index
                + int(torch.initial_seed() % 2_147_483_647)
            )
        else:
            rng = None

        if self.context_dropout_probability > 0:
            candidates = np.flatnonzero(mask)

            if len(candidates) > 2:
                drop = (
                    rng.random(len(candidates))
                    < self.context_dropout_probability
                )

                dropped_indexes = candidates[drop]
                mask[dropped_indexes] = False
                confidence[dropped_indexes] = 0.0
                coordinates[dropped_indexes] = np.nan

                if mask.sum() < 2:
                    restore = candidates[-2:]
                    mask[restore] = True
                    confidence[restore] = np.maximum(
                        confidence[restore],
                        1.0,
                    )

        if self.context_noise_std > 0:
            valid = mask & np.isfinite(
                coordinates
            ).all(axis=1)

            noise = rng.normal(
                loc=0.0,
                scale=self.context_noise_std,
                size=(int(valid.sum()), 2),
            )

            coordinates[valid] += noise

        return coordinates, mask, confidence

    def __getitem__(self, item_index: int) -> dict:
        (
            sequence_index,
            context_start,
            sequence_window_index,
        ) = self.windows[item_index]

        sequence = self.sequences[sequence_index]

        context_end = (
            context_start
            + self.spec.context_steps
        )
        target_end = (
            context_end
            + self.spec.horizon_steps
        )

        observed_uv = sequence.observed_uv[
            context_start:context_end
        ]
        observed_mask = sequence.observed_mask[
            context_start:context_end
        ]
        confidence = sequence.confidence[
            context_start:context_end
        ]

        (
            observed_uv,
            observed_mask,
            confidence,
        ) = self._augment_context(
            coordinates=observed_uv,
            mask=observed_mask,
            confidence=confidence,
            item_index=item_index,
        )

        filled_context = _interpolate_context(
            coordinates=observed_uv,
            observed_mask=observed_mask,
        )

        anchor = filled_context[-1].copy()
        context_relative = filled_context - anchor

        target_absolute = sequence.target_uv[
            context_end:target_end
        ]
        target_relative = target_absolute - anchor

        context_features = np.column_stack(
            (
                context_relative,
                confidence.astype(np.float64),
                observed_mask.astype(np.float64),
            )
        )

        return {
            "context": torch.as_tensor(
                context_features,
                dtype=torch.float32,
            ),
            "target": torch.as_tensor(
                target_relative,
                dtype=torch.float32,
            ),
            "anchor": torch.as_tensor(
                anchor,
                dtype=torch.float32,
            ),
            "sequence_id": sequence.sequence_id,
            "split": sequence.split,
            "context_source": sequence.context_source,
            "window_index": item_index,
            "sequence_window_index": sequence_window_index,
            "context_start_frame": context_start,
            "blackout_start_frame": context_end,
            "blackout_start_s": float(
                sequence.timestamps_s[context_end]
            ),
            "fps": float(sequence.fps),
            "image_width": int(sequence.image_width),
            "image_height": int(sequence.image_height),
            "video_path": str(sequence.video_path),
        }