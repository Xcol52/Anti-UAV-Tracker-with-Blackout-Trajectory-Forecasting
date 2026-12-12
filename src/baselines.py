"""Classical trajectory forecasting baselines.

These baselines support both:
- 2D image coordinates: [batch, time, 2]
- 3D world coordinates: [batch, time, 3]
"""

from __future__ import annotations

import math

import torch


def _validate_context(context: torch.Tensor) -> None:
    """Validate a batched trajectory tensor."""
    if not isinstance(context, torch.Tensor):
        raise TypeError("context must be a torch.Tensor")

    if context.ndim != 3:
        raise ValueError(
            "context must have shape "
            "[batch, time, coordinate_dimensions]"
        )

    if context.shape[0] <= 0:
        raise ValueError("context batch dimension cannot be empty")

    if context.shape[1] <= 0:
        raise ValueError("context time dimension cannot be empty")

    if context.shape[2] <= 0:
        raise ValueError(
            "context coordinate dimension cannot be empty"
        )

    if not context.is_floating_point():
        raise TypeError(
            "context must use a floating-point dtype"
        )

    if not torch.isfinite(context).all():
        raise ValueError(
            "context contains non-finite values"
        )


def _validate_horizon_steps(horizon_steps: int) -> None:
    """Validate the requested number of future samples."""
    if (
        isinstance(horizon_steps, bool)
        or not isinstance(horizon_steps, int)
        or horizon_steps <= 0
    ):
        raise ValueError(
            "horizon_steps must be a positive integer"
        )


def last_position(
    context: torch.Tensor,
    horizon_steps: int,
) -> torch.Tensor:
    """Repeat the final observed position for the full horizon.

    Args:
        context:
            Tensor shaped [batch, time, dimensions].
        horizon_steps:
            Number of future samples.

    Returns:
        Tensor shaped [batch, horizon_steps, dimensions].
    """
    _validate_context(context)
    _validate_horizon_steps(horizon_steps)

    final_position = context[:, -1:, :]

    return final_position.repeat(
        1,
        horizon_steps,
        1,
    )


def constant_velocity(
    context: torch.Tensor,
    horizon_steps: int,
    sample_hz: float,
    velocity_window_seconds: float = 0.5,
) -> torch.Tensor:
    """Extrapolate from velocity near the end of the context.

    The velocity is calculated between the final observation and an
    observation approximately `velocity_window_seconds` earlier.

    This function supports any positive coordinate dimension, including
    2D image coordinates and 3D world coordinates.

    Args:
        context:
            Tensor shaped [batch, time, dimensions].
        horizon_steps:
            Number of future samples.
        sample_hz:
            Samples per second.
        velocity_window_seconds:
            Duration used to estimate recent velocity.

    Returns:
        Tensor shaped [batch, horizon_steps, dimensions].
    """
    _validate_context(context)
    _validate_horizon_steps(horizon_steps)

    if (
        not math.isfinite(sample_hz)
        or sample_hz <= 0
    ):
        raise ValueError(
            "sample_hz must be finite and positive"
        )

    if (
        not math.isfinite(velocity_window_seconds)
        or velocity_window_seconds <= 0
    ):
        raise ValueError(
            "velocity_window_seconds must be finite and positive"
        )

    # Velocity cannot be estimated from only one context sample.
    if context.shape[1] < 2:
        return last_position(
            context=context,
            horizon_steps=horizon_steps,
        )

    requested_intervals = max(
        1,
        int(round(
            velocity_window_seconds * sample_hz
        )),
    )

    # Comparing the final sample with the sample N intervals earlier
    # requires N + 1 total samples.
    available_intervals = context.shape[1] - 1

    lookback_intervals = min(
        requested_intervals,
        available_intervals,
    )

    final_position = context[:, -1, :]

    earlier_position = context[
        :,
        -(lookback_intervals + 1),
        :,
    ]

    elapsed_seconds = (
        lookback_intervals / sample_hz
    )

    velocity = (
        final_position - earlier_position
    ) / elapsed_seconds

    future_times = (
        torch.arange(
            1,
            horizon_steps + 1,
            device=context.device,
            dtype=context.dtype,
        )
        / sample_hz
    )

    prediction = (
        final_position[:, None, :]
        + velocity[:, None, :]
        * future_times[None, :, None]
    )

    return prediction