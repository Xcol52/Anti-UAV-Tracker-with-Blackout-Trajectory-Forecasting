"""Lightweight direct multi-horizon GRU forecaster."""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import nn


@dataclass(frozen=True)
class ModelConfig:
    input_size: int = 3
    hidden_size: int = 64
    num_layers: int = 1
    horizon_steps: int = 150
    dropout: float = 0.0


class GRUForecaster(nn.Module):
    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.config = config

        gru_dropout = (
            config.dropout if config.num_layers > 1 else 0.0
        )

        self.encoder = nn.GRU(
            input_size=config.input_size,
            hidden_size=config.hidden_size,
            num_layers=config.num_layers,
            dropout=gru_dropout,
            batch_first=True,
        )

        self.forecast_head = nn.Sequential(
            nn.Linear(config.hidden_size, config.hidden_size),
            nn.ReLU(),
            nn.Linear(
                config.hidden_size,
                config.horizon_steps * 3,
            ),
        )

    def forward(self, context: torch.Tensor) -> torch.Tensor:
        _, hidden = self.encoder(context)
        encoded = hidden[-1]

        forecast = self.forecast_head(encoded)

        return forecast.view(
            context.shape[0],
            self.config.horizon_steps,
            3,
        )