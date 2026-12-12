"""Tests for classical forecasting baselines."""

import torch

from src.baselines import constant_velocity, last_position


def test_last_position_repeats_final_observation() -> None:
    context = torch.tensor(
        [
            [
                [0.0, 1.0, 2.0],
                [1.0, 2.0, 3.0],
                [2.0, 3.0, 4.0],
            ]
        ]
    )

    prediction = last_position(context, horizon_steps=5)

    assert prediction.shape == (1, 5, 3)

    expected = torch.tensor([2.0, 3.0, 4.0]).repeat(5, 1)
    assert torch.equal(prediction[0], expected)


def test_constant_velocity_extrapolates_linear_motion() -> None:
    sample_hz = 50.0
    context_steps = 150
    horizon_steps = 150

    context = torch.zeros((1, context_steps, 3))

    # One meter per second along X.
    context[0, :, 0] = (
        torch.arange(context_steps, dtype=torch.float32) / sample_hz
    )

    prediction = constant_velocity(
        context=context,
        horizon_steps=horizon_steps,
        sample_hz=sample_hz,
        velocity_window_seconds=0.5,
    )

    expected_x = (
        torch.arange(
            context_steps,
            context_steps + horizon_steps,
            dtype=torch.float32,
        )
        / sample_hz
    )

    assert prediction.shape == (1, horizon_steps, 3)
    assert torch.allclose(
        prediction[0, :, 0],
        expected_x,
        atol=1e-5,
    )
    assert torch.allclose(
        prediction[0, :, 1:],
        torch.zeros((horizon_steps, 2)),
        atol=1e-6,
    )

from src.baselines import (
    constant_velocity,
    last_position,
)


def test_last_position_supports_2d() -> None:
    context = torch.tensor(
        [
            [
                [0.0, 0.0],
                [1.0, 2.0],
                [2.0, 4.0],
            ]
        ],
        dtype=torch.float32,
    )

    prediction = last_position(
        context=context,
        horizon_steps=2,
    )

    expected = torch.tensor(
        [
            [
                [2.0, 4.0],
                [2.0, 4.0],
            ]
        ],
        dtype=torch.float32,
    )

    assert prediction.shape == (1, 2, 2)
    torch.testing.assert_close(
        prediction,
        expected,
    )


def test_constant_velocity_supports_2d() -> None:
    context = torch.tensor(
        [
            [
                [0.0, 0.0],
                [1.0, 2.0],
                [2.0, 4.0],
            ]
        ],
        dtype=torch.float32,
    )

    prediction = constant_velocity(
        context=context,
        horizon_steps=2,
        sample_hz=1.0,
        velocity_window_seconds=1.0,
    )

    expected = torch.tensor(
        [
            [
                [3.0, 6.0],
                [4.0, 8.0],
            ]
        ],
        dtype=torch.float32,
    )

    assert prediction.shape == (1, 2, 2)
    torch.testing.assert_close(
        prediction,
        expected,
    )


def test_constant_velocity_still_supports_3d() -> None:
    context = torch.tensor(
        [
            [
                [0.0, 0.0, 0.0],
                [1.0, 2.0, 3.0],
                [2.0, 4.0, 6.0],
            ]
        ],
        dtype=torch.float32,
    )

    prediction = constant_velocity(
        context=context,
        horizon_steps=2,
        sample_hz=1.0,
        velocity_window_seconds=1.0,
    )

    expected = torch.tensor(
        [
            [
                [3.0, 6.0, 9.0],
                [4.0, 8.0, 12.0],
            ]
        ],
        dtype=torch.float32,
    )

    assert prediction.shape == (1, 2, 3)
    torch.testing.assert_close(
        prediction,
        expected,
    )