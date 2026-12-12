"""Discover, validate, load, and resample RATM mocap trajectories."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd


REQUIRED_COLUMNS = (
    "timestamp",
    "frame",
    "drone_x",
    "drone_y",
    "drone_z",
)

TIMESTAMP_SCALES = {
    "s": 1.0,
    "ms": 1e-3,
    "us": 1e-6,
    "ns": 1e-9,
}

FLIGHT_PATTERN = re.compile(
    r"^flight-(?P<number>\d+)(?P<mode_letter>[ap])-(?P<trajectory>.+)$"
)


@dataclass(frozen=True)
class Flight:
    flight_id: str
    mode: str
    trajectory: str
    path: Path
    timestamps_s: np.ndarray
    positions: np.ndarray


def discover_flights(data_dir: str | Path) -> list[Path]:
    """Find all extracted mocap CSV files recursively."""
    return sorted(Path(data_dir).glob("**/csv_raw/mocap_*.csv"))


def parse_flight_metadata(path: str | Path) -> tuple[str, str, str]:
    """Extract flight ID, control mode, and trajectory family."""
    path = Path(path)
    flight_id = path.stem.removeprefix("mocap_")

    match = FLIGHT_PATTERN.fullmatch(flight_id)
    if match is None:
        raise ValueError(
            f"{path}: expected a filename like "
            "'mocap_flight-01a-ellipse.csv'"
        )

    mode_letter = match.group("mode_letter")
    mode = "autonomous" if mode_letter == "a" else "piloted"
    trajectory = match.group("trajectory")

    path_mode = None
    if "autonomous" in path.parts:
        path_mode = "autonomous"
    elif "piloted" in path.parts:
        path_mode = "piloted"

    if path_mode is not None and path_mode != mode:
        raise ValueError(
            f"{path}: filename says mode={mode}, "
            f"but directory says mode={path_mode}"
        )

    return flight_id, mode, trajectory


def validate_csv(path: str | Path) -> list[str]:
    """Validate the CSV header without loading the complete file."""
    path = Path(path)

    try:
        columns = pd.read_csv(path, nrows=0).columns.tolist()
    except Exception as exc:
        return [f"could not read CSV header: {exc}"]

    return [
        f"missing required column: {column}"
        for column in REQUIRED_COLUMNS
        if column not in columns
    ]


def load_flight(
    path: str | Path,
    timestamp_unit: str = "us",
) -> Flight:
    """Load one flight and convert timestamps to relative seconds."""
    path = Path(path)

    if timestamp_unit not in TIMESTAMP_SCALES:
        raise ValueError(
            f"timestamp_unit must be one of {sorted(TIMESTAMP_SCALES)}"
        )

    errors = validate_csv(path)
    if errors:
        raise ValueError(f"{path}: " + "; ".join(errors))

    flight_id, mode, trajectory = parse_flight_metadata(path)

    frame = pd.read_csv(path, usecols=REQUIRED_COLUMNS)

    for column in REQUIRED_COLUMNS:
        frame[column] = pd.to_numeric(frame[column], errors="coerce")

    invalid_counts = frame[list(REQUIRED_COLUMNS)].isna().sum()
    invalid_counts = invalid_counts[invalid_counts > 0]

    if not invalid_counts.empty:
        raise ValueError(
            f"{path}: invalid required values: "
            f"{invalid_counts.to_dict()}"
        )

    if len(frame) < 2:
        raise ValueError(f"{path}: at least two rows are required")

    raw_timestamps = frame["timestamp"].to_numpy(dtype=np.float64)

    if not np.isfinite(raw_timestamps).all():
        raise ValueError(f"{path}: non-finite timestamps")

    raw_differences = np.diff(raw_timestamps)

    if np.any(raw_differences <= 0):
        bad_count = int(np.count_nonzero(raw_differences <= 0))
        raise ValueError(
            f"{path}: found {bad_count} duplicate or "
            "non-increasing timestamps"
        )

    # Subtract before scaling to preserve precision as much as possible.
    timestamps_s = (
        raw_timestamps - raw_timestamps[0]
    ) * TIMESTAMP_SCALES[timestamp_unit]

    positions = frame[
        ["drone_x", "drone_y", "drone_z"]
    ].to_numpy(dtype=np.float64)

    if not np.isfinite(positions).all():
        raise ValueError(f"{path}: non-finite XYZ positions")

    return Flight(
        flight_id=flight_id,
        mode=mode,
        trajectory=trajectory,
        path=path,
        timestamps_s=timestamps_s,
        positions=positions,
    )


def resample_flight(
    flight: Flight,
    sample_hz: float = 50.0,
    max_gap_seconds: float = 0.1,
) -> Flight:
    """
    Resample a flight to a uniform time grid.

    Refuses to interpolate across large source-data gaps.
    """
    if sample_hz <= 0:
        raise ValueError("sample_hz must be positive")

    if max_gap_seconds <= 0:
        raise ValueError("max_gap_seconds must be positive")

    source_dt = np.diff(flight.timestamps_s)
    largest_gap = float(source_dt.max())

    if largest_gap > max_gap_seconds:
        raise ValueError(
            f"{flight.flight_id}: largest timestamp gap is "
            f"{largest_gap:.6f}s, exceeding the configured "
            f"{max_gap_seconds:.6f}s limit"
        )

    duration_s = float(flight.timestamps_s[-1])
    sample_count = int(np.floor(duration_s * sample_hz)) + 1

    if sample_count < 2:
        raise ValueError(
            f"{flight.flight_id}: flight is too short to resample"
        )

    target_timestamps = np.arange(
        sample_count,
        dtype=np.float64,
    ) / sample_hz

    target_positions = np.column_stack(
        [
            np.interp(
                target_timestamps,
                flight.timestamps_s,
                flight.positions[:, axis],
            )
            for axis in range(3)
        ]
    )

    return Flight(
        flight_id=flight.flight_id,
        mode=flight.mode,
        trajectory=flight.trajectory,
        path=flight.path,
        timestamps_s=target_timestamps,
        positions=target_positions,
    )


def load_manifest_split(
    manifest_path: str | Path,
    data_dir: str | Path,
    split: str,
    trajectories: tuple[str, ...] | None = None,
    timestamp_unit: str = "us",
    sample_hz: float = 50.0,
    max_gap_seconds: float = 0.1,
) -> list[Flight]:
    """Load and resample flights assigned to one split and filter."""
    manifest_path = Path(manifest_path)
    data_dir = Path(data_dir)

    with manifest_path.open("r", encoding="utf-8") as handle:
        manifest = json.load(handle)

    records = [
        record
        for record in manifest["flights"]
        if record["split"] == split
        and (
            trajectories is None
            or record["trajectory"] in trajectories
        )
    ]

    if not records:
        filter_text = (
            f" and trajectories={trajectories!r}"
            if trajectories is not None
            else ""
        )
        raise ValueError(
            f"No flights assigned to split={split!r} "
            f"{filter_text} in {manifest_path}"
        )

    flights = []

    for record in records:
        path = data_dir / record["path"]
        flight = load_flight(path, timestamp_unit=timestamp_unit)

        if flight.flight_id != record["flight_id"]:
            raise ValueError(
                f"Manifest ID {record['flight_id']} does not match "
                f"loaded ID {flight.flight_id}"
            )

        flights.append(
            resample_flight(
                flight,
                sample_hz=sample_hz,
                max_gap_seconds=max_gap_seconds,
            )
        )

    return flights