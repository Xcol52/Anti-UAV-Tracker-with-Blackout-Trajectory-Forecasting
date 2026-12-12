"""GRU model for causal 2D UAV image-trajectory forecasting."""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import nn


@dataclass(frozen=True)
class PixelModelConfig:
    """Configuration for the 2D image-trajectory GRU."""

    input_size: int = 4
    output_size: int = 2
    hidden_size: int = 64
    num_layers: int = 1
    horizon_steps: int = 60
    dropout: float = 0.0

    def __post_init__(self) -> None:
        for name, value in (
            ("input_size", self.input_size),
            ("output_size", self.output_size),
            ("hidden_size", self.hidden_size),
            ("num_layers", self.num_layers),
            ("horizon_steps", self.horizon_steps),
        ):
            if value <= 0:
                raise ValueError(
                    f"{name} must be positive, got {value}"
                )

        if not 0 <= self.dropout < 1:
            raise ValueError(
                "dropout must be in [0, 1)"
            )


class PixelGRUForecaster(nn.Module):
    """
    Encode observed image-space motion and directly predict the future path.

    The future target is never passed into forward().
    """

    def __init__(
        self,
        config: PixelModelConfig,
    ) -> None:
        super().__init__()

        self.config = config

        recurrent_dropout = (
            config.dropout
            if config.num_layers > 1
            else 0.0
        )

        self.encoder = nn.GRU(
            input_size=config.input_size,
            hidden_size=config.hidden_size,
            num_layers=config.num_layers,
            dropout=recurrent_dropout,
            batch_first=True,
        )

        self.forecast_head = nn.Sequential(
            nn.Linear(
                config.hidden_size,
                config.hidden_size,
            ),
            nn.ReLU(),
            nn.Dropout(config.dropout),
            nn.Linear(
                config.hidden_size,
                config.horizon_steps
                * config.output_size,
            ),
        )

    def forward(
        self,
        context: torch.Tensor,
    ) -> torch.Tensor:
        if context.ndim != 3:
            raise ValueError(
                "context must have shape [batch, time, features]"
            )

        if context.shape[-1] != self.config.input_size:
            raise ValueError(
                f"Expected {self.config.input_size} input features, "
                f"got {context.shape[-1]}"
            )

        if not torch.isfinite(context).all():
            raise ValueError(
                "context contains non-finite values"
            )

        _, hidden = self.encoder(context)

        final_hidden = hidden[-1]
        flat_forecast = self.forecast_head(
            final_hidden
        )

        return flat_forecast.reshape(
            context.shape[0],
            self.config.horizon_steps,
            self.config.output_size,
        )