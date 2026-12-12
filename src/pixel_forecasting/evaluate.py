"""Evaluate the 2D Anti-UAV GRU and image-space baselines."""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from src.baselines import (
    constant_velocity,
    last_position,
)
from src.pixel_forecasting.dataset import (
    PixelTrajectoryWindowDataset,
    PixelWindowSpec,
    load_pixel_sequences,
)
from src.pixel_forecasting.model import (
    PixelGRUForecaster,
    PixelModelConfig,
)


def choose_device(requested: str) -> torch.device:
    if requested == "auto":
        return torch.device(
            "cuda"
            if torch.cuda.is_available()
            else "cpu"
        )

    device = torch.device(requested)

    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA was requested but is unavailable"
        )

    return device


def load_checkpoint(
    path: Path,
    device: torch.device,
) -> tuple[
    PixelGRUForecaster,
    PixelWindowSpec,
    dict[str, Any],
]:
    if not path.is_file():
        raise FileNotFoundError(
            f"Checkpoint does not exist: {path}"
        )

    checkpoint = torch.load(
        path,
        map_location=device,
        weights_only=True,
    )

    required = {
        "model_config",
        "window_spec",
        "model_state_dict",
    }
    missing = required.difference(checkpoint)

    if missing:
        raise KeyError(
            f"Checkpoint is missing keys: {sorted(missing)}"
        )

    model_config = PixelModelConfig(
        **checkpoint["model_config"]
    )
    spec = PixelWindowSpec(
        **checkpoint["window_spec"]
    )

    if (
        model_config.horizon_steps
        != spec.horizon_steps
    ):
        raise ValueError(
            "Checkpoint model and window horizon disagree"
        )

    model = PixelGRUForecaster(
        model_config
    )
    model.load_state_dict(
        checkpoint["model_state_dict"],
        strict=True,
    )
    model.to(device)
    model.eval()

    return model, spec, checkpoint


def aggregate_model_metrics(
    pixel_errors: list[np.ndarray],
    normalized_errors: list[np.ndarray],
    inside_image: list[np.ndarray],
    sample_hz: float,
) -> dict[str, float]:
    pixel_error = np.concatenate(
        pixel_errors,
        axis=0,
    )
    normalized_error = np.concatenate(
        normalized_errors,
        axis=0,
    )
    inside = np.concatenate(
        inside_image,
        axis=0,
    )

    metrics = {
        "window_count": int(pixel_error.shape[0]),
        "ade_px": float(pixel_error.mean()),
        "median_displacement_error_px": float(
            np.median(pixel_error)
        ),
        "p95_displacement_error_px": float(
            np.percentile(pixel_error, 95)
        ),
        "fde_px": float(
            pixel_error[:, -1].mean()
        ),
        "median_fde_px": float(
            np.median(pixel_error[:, -1])
        ),
        "p95_fde_px": float(
            np.percentile(
                pixel_error[:, -1],
                95,
            )
        ),
        "ade_normalized": float(
            normalized_error.mean()
        ),
        "fde_normalized": float(
            normalized_error[:, -1].mean()
        ),
        "inside_image_rate": float(
            inside.mean()
        ),
    }

    horizon_steps = pixel_error.shape[1]

    for seconds in (0.5, 1.0, 2.0, 3.0):
        index = min(
            int(round(seconds * sample_hz)) - 1,
            horizon_steps - 1,
        )

        metrics[
            f"error_at_{seconds:g}s_px"
        ] = float(
            pixel_error[:, index].mean()
        )

    return metrics


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Evaluate the Anti-UAV 2D trajectory forecaster."
        )
    )

    parser.add_argument(
        "--data-root",
        type=Path,
        default=Path("data/MITANTI-UAV"),
    )
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=Path("checkpoints/pixel_gru.pt"),
    )
    parser.add_argument(
        "--split",
        choices=("val", "test"),
        default="val",
    )
    parser.add_argument(
        "--context-source",
        choices=("ground_truth", "detections"),
        default="ground_truth",
    )
    parser.add_argument(
        "--tracks-root",
        type=Path,
        default=Path("artifacts/anti_uav_tracks"),
    )
    parser.add_argument(
        "--sequence-id",
        action="append",
        default=None,
        help=(
            "Optional sequence ID. Repeat to select multiple sequences."
        ),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path(
            "artifacts/pixel_gru_validation"
        ),
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=256,
    )
    parser.add_argument(
        "--minimum-context-observed-fraction",
        type=float,
        default=0.90,
    )
    parser.add_argument(
        "--velocity-window-seconds",
        type=float,
        default=0.5,
    )
    parser.add_argument(
        "--device",
        default="auto",
    )

    args = parser.parse_args()

    device = choose_device(args.device)

    checkpoint_path = (
        args.checkpoint
        .expanduser()
        .resolve()
    )

    model, spec, checkpoint = load_checkpoint(
        checkpoint_path,
        device,
    )

    sequences = load_pixel_sequences(
        dataset_root=args.data_root,
        split=args.split,
        spec=spec,
        context_source=args.context_source,
        tracks_root=(
            args.tracks_root
            if args.context_source == "detections"
            else None
        ),
        sequence_ids=args.sequence_id,
    )

    dataset = PixelTrajectoryWindowDataset(
        sequences=sequences,
        spec=spec,
        minimum_context_observed_fraction=(
            args.minimum_context_observed_fraction
        ),
        context_noise_std=0.0,
        context_dropout_probability=0.0,
    )

    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=0,
        pin_memory=device.type == "cuda",
    )

    model_errors: dict[
        str,
        dict[str, list[np.ndarray]],
    ] = {
        name: {
            "pixel": [],
            "normalized": [],
            "inside": [],
        }
        for name in (
            "last_position",
            "constant_velocity",
            "gru",
        )
    }

    per_window_rows: list[dict] = []

    with torch.no_grad():
        for batch in loader:
            context = batch["context"].to(
                device
            )
            target_relative = batch["target"].to(
                device
            )
            anchor = batch["anchor"].to(
                device
            )

            coordinate_context = context[:, :, :2]

            predictions = {
                "last_position": last_position(
                    coordinate_context,
                    horizon_steps=spec.horizon_steps,
                ),
                "constant_velocity": constant_velocity(
                    context=coordinate_context,
                    horizon_steps=spec.horizon_steps,
                    sample_hz=spec.sample_hz,
                    velocity_window_seconds=(
                        args.velocity_window_seconds
                    ),
                ),
                "gru": model(context),
            }

            target_absolute = (
                target_relative
                + anchor[:, None, :]
            )

            image_width = (
                batch["image_width"]
                .detach()
                .cpu()
                .numpy()
                .astype(np.float64)
            )
            image_height = (
                batch["image_height"]
                .detach()
                .cpu()
                .numpy()
                .astype(np.float64)
            )

            dimensions = np.column_stack(
                (image_width, image_height)
            )

            target_numpy = (
                target_relative
                .detach()
                .cpu()
                .numpy()
            )
            target_absolute_numpy = (
                target_absolute
                .detach()
                .cpu()
                .numpy()
            )

            for model_name, prediction in predictions.items():
                prediction_numpy = (
                    prediction
                    .detach()
                    .cpu()
                    .numpy()
                )

                prediction_absolute = (
                    prediction
                    + anchor[:, None, :]
                ).detach().cpu().numpy()

                normalized_delta = (
                    prediction_numpy
                    - target_numpy
                )

                normalized_error = np.linalg.norm(
                    normalized_delta,
                    axis=-1,
                )

                pixel_delta = (
                    normalized_delta
                    * dimensions[:, None, :]
                )

                pixel_error = np.linalg.norm(
                    pixel_delta,
                    axis=-1,
                )

                inside = (
                    (prediction_absolute[:, :, 0] >= 0)
                    & (prediction_absolute[:, :, 0] <= 1)
                    & (prediction_absolute[:, :, 1] >= 0)
                    & (prediction_absolute[:, :, 1] <= 1)
                )

                model_errors[model_name][
                    "pixel"
                ].append(pixel_error)

                model_errors[model_name][
                    "normalized"
                ].append(normalized_error)

                model_errors[model_name][
                    "inside"
                ].append(inside)

                for index in range(
                    prediction_numpy.shape[0]
                ):
                    per_window_rows.append(
                        {
                            "model": model_name,
                            "sequence_id": (
                                batch["sequence_id"][index]
                            ),
                            "split": args.split,
                            "context_source": (
                                args.context_source
                            ),
                            "window_index": int(
                                batch["window_index"][
                                    index
                                ]
                            ),
                            "sequence_window_index": int(
                                batch[
                                    "sequence_window_index"
                                ][index]
                            ),
                            "blackout_start_frame": int(
                                batch[
                                    "blackout_start_frame"
                                ][index]
                            ),
                            "blackout_start_s": float(
                                batch[
                                    "blackout_start_s"
                                ][index]
                            ),
                            "ade_px": float(
                                pixel_error[index].mean()
                            ),
                            "fde_px": float(
                                pixel_error[index, -1]
                            ),
                            "ade_normalized": float(
                                normalized_error[
                                    index
                                ].mean()
                            ),
                            "fde_normalized": float(
                                normalized_error[
                                    index, -1
                                ]
                            ),
                            "inside_image_rate": float(
                                inside[index].mean()
                            ),
                            "target_endpoint_u": float(
                                target_absolute_numpy[
                                    index, -1, 0
                                ]
                            ),
                            "target_endpoint_v": float(
                                target_absolute_numpy[
                                    index, -1, 1
                                ]
                            ),
                            "prediction_endpoint_u": float(
                                prediction_absolute[
                                    index, -1, 0
                                ]
                            ),
                            "prediction_endpoint_v": float(
                                prediction_absolute[
                                    index, -1, 1
                                ]
                            ),
                        }
                    )

    summary = {
        "split": args.split,
        "context_source": args.context_source,
        "sequence_count": len(sequences),
        "sequence_ids": [
            sequence.sequence_id
            for sequence in sequences
        ],
        "window_spec": asdict(spec),
        "checkpoint": str(checkpoint_path),
        "checkpoint_best_epoch": checkpoint.get(
            "best_epoch"
        ),
        "models": {},
    }

    for model_name, values in model_errors.items():
        summary["models"][model_name] = (
            aggregate_model_metrics(
                pixel_errors=values["pixel"],
                normalized_errors=values["normalized"],
                inside_image=values["inside"],
                sample_hz=spec.sample_hz,
            )
        )

    output_dir = (
        args.output_dir
        .expanduser()
        .resolve()
    )
    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    summary_path = (
        output_dir
        / f"{args.split}_summary.json"
    )
    windows_path = (
        output_dir
        / f"{args.split}_windows.csv"
    )

    with summary_path.open(
        "w",
        encoding="utf-8",
    ) as handle:
        json.dump(
            summary,
            handle,
            indent=2,
        )

    pd.DataFrame(
        per_window_rows
    ).to_csv(
        windows_path,
        index=False,
    )

    print(json.dumps(summary, indent=2))
    print(f"Summary: {summary_path}")
    print(f"Per-window results: {windows_path}")


if __name__ == "__main__":
    main()