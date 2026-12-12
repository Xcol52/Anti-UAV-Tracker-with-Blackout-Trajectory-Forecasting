"""Tests that blackout forecasting uses no future observations."""

from pathlib import Path

import numpy as np
import torch

from src.data_prep import Flight
from src.dataset import TrajectoryWindowDataset, WindowSpec
from src.model import GRUForecaster, ModelConfig


def make_flight(positions: np.ndarray, sample_hz: float = 50.0) -> Flight:
    timestamps = np.arange(len(positions), dtype=np.float64) / sample_hz

    return Flight(
        flight_id="flight-00a-synthetic",
        mode="autonomous",
        trajectory="synthetic",
        path=Path("synthetic.csv"),
        timestamps_s=timestamps,
        positions=positions.astype(np.float64),
    )


def test_three_second_blackout_shapes() -> None:
    sample_hz = 50.0
    row_count = 400

    time = np.arange(row_count, dtype=np.float64) / sample_hz
    positions = np.column_stack(
        (
            time,
            0.5 * time,
            np.sin(time),
        )
    )

    spec = WindowSpec(
        sample_hz=sample_hz,
        context_seconds=3.0,
        horizon_seconds=3.0,
        stride_seconds=0.5,
    )

    dataset = TrajectoryWindowDataset(
        flights=[make_flight(positions)],
        spec=spec,
        position_scale=np.ones(3, dtype=np.float32),
    )

    sample = dataset[0]

    assert sample["context"].shape == (150, 3)
    assert sample["target"].shape == (150, 3)

    # Context coordinates are relative to the final observed position.
    assert torch.allclose(
        sample["context"][-1],
        torch.zeros(3),
        atol=1e-6,
    )


def test_future_changes_do_not_change_model_input() -> None:
    """Changing hidden/post-blackout data must not change the context."""
    sample_hz = 50.0
    row_count = 400

    time = np.arange(row_count, dtype=np.float64) / sample_hz
    original_positions = np.column_stack(
        (
            time,
            time**2,
            np.sin(time),
        )
    )

    modified_positions = original_positions.copy()

    # The first window has 150 context samples. Change everything after it.
    modified_positions[150:] += np.array([100.0, -50.0, 25.0])

    spec = WindowSpec(
        sample_hz=sample_hz,
        context_seconds=3.0,
        horizon_seconds=3.0,
        stride_seconds=0.5,
    )

    scale = np.ones(3, dtype=np.float32)

    original_dataset = TrajectoryWindowDataset(
        [make_flight(original_positions)],
        spec,
        scale,
    )
    modified_dataset = TrajectoryWindowDataset(
        [make_flight(modified_positions)],
        spec,
        scale,
    )

    original_sample = original_dataset[0]
    modified_sample = modified_dataset[0]

    # The model input must be exactly the same.
    assert torch.equal(
        original_sample["context"],
        modified_sample["context"],
    )

    # The hidden labels should differ because we modified the future.
    assert not torch.equal(
        original_sample["target"],
        modified_sample["target"],
    )


def test_model_prediction_is_independent_of_hidden_target() -> None:
    """Identical histories must produce identical forecasts."""
    torch.manual_seed(2026)

    sample_hz = 50.0
    row_count = 400
    time = np.arange(row_count, dtype=np.float64) / sample_hz

    original_positions = np.column_stack(
        (time, np.cos(time), np.sin(time))
    )
    modified_positions = original_positions.copy()
    modified_positions[150:] += 100.0

    spec = WindowSpec(
        sample_hz=sample_hz,
        context_seconds=3.0,
        horizon_seconds=3.0,
        stride_seconds=0.5,
    )

    scale = np.ones(3, dtype=np.float32)

    first = TrajectoryWindowDataset(
        [make_flight(original_positions)],
        spec,
        scale,
    )[0]

    second = TrajectoryWindowDataset(
        [make_flight(modified_positions)],
        spec,
        scale,
    )[0]

    model = GRUForecaster(
        ModelConfig(
            input_size=3,
            hidden_size=16,
            num_layers=1,
            horizon_steps=150,
            dropout=0.0,
        )
    )
    model.eval()

    with torch.no_grad():
        first_prediction = model(first["context"].unsqueeze(0))
        second_prediction = model(second["context"].unsqueeze(0))

    assert torch.equal(first_prediction, second_prediction)