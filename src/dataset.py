"""Generate causal trajectory-blackout windows."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
from torch.utils.data import Dataset

from src.data_prep import Flight


@dataclass(frozen=True)
class WindowSpec:
    sample_hz: float = 50.0
    context_seconds: float = 3.0
    horizon_seconds: float = 3.0
    stride_seconds: float = 0.5

    @property
    def context_steps(self) -> int:
        return self._seconds_to_steps(self.context_seconds)

    @property
    def horizon_steps(self) -> int:
        return self._seconds_to_steps(self.horizon_seconds)

    @property
    def stride_steps(self) -> int:
        return self._seconds_to_steps(self.stride_seconds)

    def _seconds_to_steps(self, seconds: float) -> int:
        steps = int(round(seconds * self.sample_hz))
        if steps <= 0:
            raise ValueError("Window durations must produce positive steps")
        return steps


def window_starts(flight: Flight, spec: WindowSpec) -> range:
    required_steps = spec.context_steps + spec.horizon_steps
    last_start = len(flight.positions) - required_steps

    if last_start < 0:
        return range(0)

    return range(0, last_start + 1, spec.stride_steps)


def compute_position_scale(
    flights: list[Flight],
    spec: WindowSpec,
) -> np.ndarray:
    """
    Compute per-axis RMS displacement using training windows only.

    Relative trajectories are anchored at the final observed point, so
    zero is meaningful and we divide by scale without subtracting a mean.
    """
    squared_sum = np.zeros(3, dtype=np.float64)
    value_count = 0

    for flight in flights:
        for start in window_starts(flight, spec):
            context_end = start + spec.context_steps
            target_end = context_end + spec.horizon_steps

            anchor = flight.positions[context_end - 1]
            relative = (
                flight.positions[start:target_end] - anchor
            )

            squared_sum += np.square(relative).sum(axis=0)
            value_count += len(relative)

    if value_count == 0:
        raise ValueError("No valid training windows were generated")

    scale = np.sqrt(squared_sum / value_count)
    return np.maximum(scale, 1e-6)


class TrajectoryWindowDataset(Dataset):
    def __init__(
        self,
        flights: list[Flight],
        spec: WindowSpec,
        position_scale: np.ndarray,
    ) -> None:
        self.flights = flights
        self.spec = spec
        self.position_scale = np.asarray(
            position_scale,
            dtype=np.float32,
        )

        if self.position_scale.shape != (3,):
            raise ValueError("position_scale must contain three values")

        if np.any(self.position_scale <= 0):
            raise ValueError("position_scale values must be positive")

        self.references: list[tuple[int, int]] = []

        for flight_index, flight in enumerate(flights):
            for start in window_starts(flight, spec):
                self.references.append((flight_index, start))

        if not self.references:
            raise ValueError("No valid trajectory windows were generated")

    def __len__(self) -> int:
        return len(self.references)

    def __getitem__(self, index: int) -> dict:
        flight_index, start = self.references[index]
        flight = self.flights[flight_index]

        context_end = start + self.spec.context_steps
        target_end = context_end + self.spec.horizon_steps

        anchor = flight.positions[context_end - 1].astype(np.float32)

        context = (
            flight.positions[start:context_end].astype(np.float32)
            - anchor
        ) / self.position_scale

        target = (
            flight.positions[context_end:target_end].astype(np.float32)
            - anchor
        ) / self.position_scale

        return {
            "context": torch.from_numpy(context),
            "target": torch.from_numpy(target),
            "anchor": torch.from_numpy(anchor),
            "flight_id": flight.flight_id,
            "mode": flight.mode,
            "trajectory": flight.trajectory,
            "blackout_start_s": float(
                flight.timestamps_s[context_end - 1]
            ),
        }