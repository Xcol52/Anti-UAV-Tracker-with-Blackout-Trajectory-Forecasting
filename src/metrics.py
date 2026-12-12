"""Shared forecasting metrics."""

from __future__ import annotations

import numpy as np


def summarize_predictions(
    prediction: np.ndarray,
    target: np.ndarray,
    sample_hz: float,
    horizons_s: tuple[float, ...] = (0.5, 1.0, 2.0, 3.0),
) -> dict[str, float]:
    if prediction.shape != target.shape:
        raise ValueError(
            f"Shape mismatch: {prediction.shape} != {target.shape}"
        )

    if prediction.ndim != 3 or prediction.shape[-1] != 3:
        raise ValueError("Arrays must have shape [windows, time, 3]")

    difference = prediction - target
    distance = np.linalg.norm(difference, axis=-1)

    metrics = {
        "window_count": int(prediction.shape[0]),
        "ade_m": float(distance.mean()),
        "median_displacement_error_m": float(
            np.median(distance)
        ),
        "p95_displacement_error_m": float(
            np.percentile(distance, 95)
        ),
        "fde_m": float(distance[:, -1].mean()),
        "median_fde_m": float(np.median(distance[:, -1])),
        "p95_fde_m": float(
            np.percentile(distance[:, -1], 95)
        ),
        "x_rmse_m": float(
            np.sqrt(np.mean(np.square(difference[:, :, 0])))
        ),
        "y_rmse_m": float(
            np.sqrt(np.mean(np.square(difference[:, :, 1])))
        ),
        "z_rmse_m": float(
            np.sqrt(np.mean(np.square(difference[:, :, 2])))
        ),
    }

    for horizon_s in horizons_s:
        index = int(round(horizon_s * sample_hz)) - 1
        if 0 <= index < distance.shape[1]:
            metrics[f"error_at_{horizon_s:g}s_m"] = float(
                distance[:, index].mean()
            )

    return metrics