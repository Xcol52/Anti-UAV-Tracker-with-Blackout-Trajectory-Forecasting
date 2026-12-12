"""Train a GRU trajectory forecaster."""

from __future__ import annotations

import argparse
import json
import random
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader

from src.data_prep import load_manifest_split
from src.dataset import (
    TrajectoryWindowDataset,
    WindowSpec,
    compute_position_scale,
)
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


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def run_epoch(
    model: nn.Module,
    loader: DataLoader,
    loss_function: nn.Module,
    device: torch.device,
    optimizer: torch.optim.Optimizer | None,
) -> float:
    training = optimizer is not None
    model.train(training)

    total_loss = 0.0
    total_examples = 0

    for batch in loader:
        context = batch["context"].to(
            device,
            non_blocking=True,
        )
        target = batch["target"].to(
            device,
            non_blocking=True,
        )

        if training:
            optimizer.zero_grad(set_to_none=True)

        with torch.set_grad_enabled(training):
            prediction = model(context)
            loss = loss_function(prediction, target)

            if training:
                loss.backward()
                nn.utils.clip_grad_norm_(
                    model.parameters(),
                    max_norm=1.0,
                )
                optimizer.step()

        batch_size = context.shape[0]
        total_loss += float(loss.item()) * batch_size
        total_examples += batch_size

    return total_loss / total_examples


def main() -> None:
    parser = argparse.ArgumentParser()

    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument(
        "--manifest",
        type=Path,
        default=Path("configs/split_manifest.json"),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("checkpoints/gru_forecaster.pt"),
    )
    parser.add_argument(
        "--trajectories",
        nargs="+",
        choices=TRAJECTORY_CHOICES,
        default=list(TRAJECTORY_CHOICES),
        help="Trajectory families used for training and validation.",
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

    parser.add_argument("--hidden-size", type=int, default=64)
    parser.add_argument("--num-layers", type=int, default=1)
    parser.add_argument("--dropout", type=float, default=0.0)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--patience", type=int, default=12)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--device", default="auto")

    args = parser.parse_args()

    set_seed(args.seed)
    device = choose_device(args.device)

    spec = WindowSpec(
        sample_hz=args.sample_hz,
        context_seconds=args.context_seconds,
        horizon_seconds=args.horizon_seconds,
        stride_seconds=args.stride_seconds,
    )

    print(f"Using device: {device}")
    print("Loading training flights...")

    train_flights = load_manifest_split(
        manifest_path=args.manifest,
        data_dir=args.data_dir,
        split="train",
        trajectories=tuple(args.trajectories),
        timestamp_unit=args.timestamp_unit,
        sample_hz=args.sample_hz,
        max_gap_seconds=args.max_gap_seconds,
    )

    print("Loading validation flights...")

    validation_flights = load_manifest_split(
        manifest_path=args.manifest,
        data_dir=args.data_dir,
        split="validation",
        trajectories=tuple(args.trajectories),
        timestamp_unit=args.timestamp_unit,
        sample_hz=args.sample_hz,
        max_gap_seconds=args.max_gap_seconds,
    )

    position_scale = compute_position_scale(
        train_flights,
        spec,
    )

    train_dataset = TrajectoryWindowDataset(
        train_flights,
        spec,
        position_scale,
    )
    validation_dataset = TrajectoryWindowDataset(
        validation_flights,
        spec,
        position_scale,
    )

    print(f"Training flights: {len(train_flights)}")
    print(f"Validation flights: {len(validation_flights)}")
    print(f"Training windows: {len(train_dataset):,}")
    print(f"Validation windows: {len(validation_dataset):,}")
    print(f"Position scale: {position_scale.tolist()}")

    generator = torch.Generator()
    generator.manual_seed(args.seed)

    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=device.type == "cuda",
        generator=generator,
    )

    validation_loader = DataLoader(
        validation_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=device.type == "cuda",
    )

    model_config = ModelConfig(
        input_size=3,
        hidden_size=args.hidden_size,
        num_layers=args.num_layers,
        horizon_steps=spec.horizon_steps,
        dropout=args.dropout,
    )

    model = GRUForecaster(model_config).to(device)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.learning_rate,
        weight_decay=args.weight_decay,
    )

    loss_function = nn.SmoothL1Loss()

    best_validation_loss = float("inf")
    epochs_without_improvement = 0
    history = []

    args.output.parent.mkdir(parents=True, exist_ok=True)

    for epoch in range(1, args.epochs + 1):
        train_loss = run_epoch(
            model,
            train_loader,
            loss_function,
            device,
            optimizer,
        )

        validation_loss = run_epoch(
            model,
            validation_loader,
            loss_function,
            device,
            optimizer=None,
        )

        history.append(
            {
                "epoch": epoch,
                "train_loss": train_loss,
                "validation_loss": validation_loss,
            }
        )

        print(
            f"Epoch {epoch:03d} | "
            f"train={train_loss:.6f} | "
            f"validation={validation_loss:.6f}"
        )

        if validation_loss < best_validation_loss - 1e-7:
            best_validation_loss = validation_loss
            epochs_without_improvement = 0

            checkpoint = {
                "format_version": 1,
                "model_type": "GRUForecaster",
                "model_config": asdict(model_config),
                "window_spec": asdict(spec),
                "position_scale": position_scale.tolist(),
                "timestamp_unit": args.timestamp_unit,
                "max_gap_seconds": args.max_gap_seconds,
                "seed": args.seed,
                "training_trajectories": list(args.trajectories),
                "best_validation_loss": best_validation_loss,
                "model_state_dict": model.state_dict(),
            }

            temporary_path = args.output.with_suffix(".tmp")
            torch.save(checkpoint, temporary_path)
            temporary_path.replace(args.output)

            print(f"  Saved checkpoint: {args.output}")
        else:
            epochs_without_improvement += 1

        if epochs_without_improvement >= args.patience:
            print(
                f"Early stopping after {epoch} epochs; "
                f"best validation loss={best_validation_loss:.6f}"
            )
            break

    history_path = args.output.with_suffix(".history.json")
    with history_path.open("w", encoding="utf-8") as handle:
        json.dump(history, handle, indent=2)

    print(f"Training history: {history_path}")


if __name__ == "__main__":
    main()