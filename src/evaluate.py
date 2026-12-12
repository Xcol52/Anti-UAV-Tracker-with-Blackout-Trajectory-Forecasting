"""Evaluate classical baselines and an optional GRU checkpoint."""

from __future__ import annotations

import argparse
import csv
import json
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from src.baselines import constant_velocity, last_position
from src.data_prep import load_manifest_split
from src.dataset import (
    TrajectoryWindowDataset,
    WindowSpec,
    compute_position_scale,
)
from src.metrics import summarize_predictions
from src.model import GRUForecaster, ModelConfig


TRAJECTORY_CHOICES = ("ellipse", "lemniscate", "trackRATM")


def choose_device(requested: str) -> torch.device:
    if requested != "auto":
        return torch.device(requested)

    if torch.cuda.is_available():
        return torch.device("cuda")

    if torch.backends.mps.is_available():
        return torch.device("mps")

    return torch.device("cpu")


def main() -> None:
    parser = argparse.ArgumentParser()

    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument(
        "--manifest",
        type=Path,
        default=Path("configs/split_manifest.json"),
    )
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=None,
        help="Optional GRU checkpoint. Omit for baseline-only evaluation.",
    )
    parser.add_argument(
        "--split",
        choices=["validation", "test"],
        default="test",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("artifacts/evaluation"),
    )
    parser.add_argument(
        "--trajectories",
        nargs="+",
        choices=TRAJECTORY_CHOICES,
        default=None,
        help="Only evaluate flights from these trajectory families.",
    )

    parser.add_argument("--timestamp-unit", default="us")
    parser.add_argument("--sample-hz", type=float, default=50.0)
    parser.add_argument(
        "--context-seconds",
        type=float,
        default=3.0,
    )
    parser.add_argument(
        "--horizon-seconds",
        type=float,
        default=3.0,
    )
    parser.add_argument(
        "--stride-seconds",
        type=float,
        default=0.5,
    )
    parser.add_argument(
        "--max-gap-seconds",
        type=float,
        default=0.1,
    )
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--device", default="auto")

    args = parser.parse_args()
    device = choose_device(args.device)

    model = None

    if args.checkpoint is not None:
        checkpoint = torch.load(
            args.checkpoint,
            map_location="cpu",
            weights_only=True,
        )

        model_config = ModelConfig(
            **checkpoint["model_config"]
        )
        spec = WindowSpec(**checkpoint["window_spec"])
        position_scale = np.asarray(
            checkpoint["position_scale"],
            dtype=np.float32,
        )
        timestamp_unit = checkpoint["timestamp_unit"]
        max_gap_seconds = checkpoint["max_gap_seconds"]

        model = GRUForecaster(model_config)
        model.load_state_dict(checkpoint["model_state_dict"])
        model.to(device)
        model.eval()
    else:
        spec = WindowSpec(
            sample_hz=args.sample_hz,
            context_seconds=args.context_seconds,
            horizon_seconds=args.horizon_seconds,
            stride_seconds=args.stride_seconds,
        )
        timestamp_unit = args.timestamp_unit
        max_gap_seconds = args.max_gap_seconds

        # Normalization must be calculated from training flights only.
        train_flights = load_manifest_split(
            manifest_path=args.manifest,
            data_dir=args.data_dir,
            split="train",
            trajectories=(
                tuple(args.trajectories)
                if args.trajectories is not None
                else None
            ),
            timestamp_unit=timestamp_unit,
            sample_hz=spec.sample_hz,
            max_gap_seconds=max_gap_seconds,
        )

        position_scale = compute_position_scale(
            train_flights,
            spec,
        )

    evaluation_flights = load_manifest_split(
        manifest_path=args.manifest,
        data_dir=args.data_dir,
        split=args.split,
        trajectories=(
            tuple(args.trajectories)
            if args.trajectories is not None
            else None
        ),
        timestamp_unit=timestamp_unit,
        sample_hz=spec.sample_hz,
        max_gap_seconds=max_gap_seconds,
    )

    dataset = TrajectoryWindowDataset(
        evaluation_flights,
        spec,
        position_scale,
    )

    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=device.type == "cuda",
    )

    collected_targets = []
    collected_predictions: dict[str, list[np.ndarray]] = {
        "last_position": [],
        "constant_velocity": [],
    }

    if model is not None:
        collected_predictions["gru"] = []

    per_window_rows = []
    scale_tensor = torch.tensor(
        position_scale,
        dtype=torch.float32,
        device=device,
    ).view(1, 1, 3)

    with torch.no_grad():
        for batch in loader:
            context = batch["context"].to(device)
            target = batch["target"].to(device)

            predictions = {
                "last_position": last_position(
                    context,
                    spec.horizon_steps,
                ),
                "constant_velocity": constant_velocity(
                    context,
                    spec.horizon_steps,
                    spec.sample_hz,
                ),
            }

            if model is not None:
                predictions["gru"] = model(context)

            target_m = target * scale_tensor
            target_array = target_m.cpu().numpy()
            collected_targets.append(target_array)

            for name, prediction in predictions.items():
                prediction_m = prediction * scale_tensor
                prediction_array = prediction_m.cpu().numpy()
                collected_predictions[name].append(prediction_array)

                distance = np.linalg.norm(
                    prediction_array - target_array,
                    axis=-1,
                )

                for index in range(len(distance)):
                    per_window_rows.append(
                        {
                            "model": name,
                            "flight_id": batch["flight_id"][index],
                            "mode": batch["mode"][index],
                            "trajectory": batch["trajectory"][index],
                            "blackout_start_s": float(
                                batch["blackout_start_s"][index]
                            ),
                            "ade_m": float(distance[index].mean()),
                            "fde_m": float(distance[index, -1]),
                        }
                    )

    targets = np.concatenate(collected_targets, axis=0)
    summary = {
        "split": args.split,
        "window_spec": asdict(spec),
        "position_scale": position_scale.tolist(),
        "models": {},
    }

    for name, batches in collected_predictions.items():
        prediction = np.concatenate(batches, axis=0)

        summary["models"][name] = summarize_predictions(
            prediction,
            targets,
            sample_hz=spec.sample_hz,
        )

    args.output_dir.mkdir(parents=True, exist_ok=True)

    summary_path = args.output_dir / f"{args.split}_summary.json"
    windows_path = args.output_dir / f"{args.split}_windows.csv"

    with summary_path.open("w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2)

    with windows_path.open(
        "w",
        encoding="utf-8",
        newline="",
    ) as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=[
                "model",
                "flight_id",
                "mode",
                "trajectory",
                "blackout_start_s",
                "ade_m",
                "fde_m",
            ],
        )
        writer.writeheader()
        writer.writerows(per_window_rows)

    print(json.dumps(summary, indent=2))
    print(f"\nSummary: {summary_path}")
    print(f"Per-window results: {windows_path}")


if __name__ == "__main__":
    main()