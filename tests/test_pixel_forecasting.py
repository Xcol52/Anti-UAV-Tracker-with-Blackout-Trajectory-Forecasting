"""Tests for the 2D Anti-UAV forecaster."""

import torch

from src.pixel_forecasting.dataset import (
    PixelWindowSpec,
)
from src.pixel_forecasting.model import (
    PixelGRUForecaster,
    PixelModelConfig,
)


def test_pixel_window_spec() -> None:
    spec = PixelWindowSpec()

    assert spec.context_steps == 60
    assert spec.horizon_steps == 60
    assert spec.stride_steps == 10


def test_pixel_gru_output_shape() -> None:
    config = PixelModelConfig(
        input_size=4,
        output_size=2,
        hidden_size=16,
        num_layers=1,
        horizon_steps=60,
    )

    model = PixelGRUForecaster(config)

    context = torch.zeros(
        3,
        60,
        4,
    )

    output = model(context)

    assert output.shape == (3, 60, 2)


def test_pixel_model_does_not_accept_future() -> None:
    config = PixelModelConfig(
        input_size=4,
        output_size=2,
        hidden_size=16,
        horizon_steps=60,
    )

    model = PixelGRUForecaster(config)
    model.eval()

    context = torch.randn(
        2,
        60,
        4,
    )

    with torch.no_grad():
        first = model(context)
        second = model(context.clone())

    assert torch.equal(first, second)