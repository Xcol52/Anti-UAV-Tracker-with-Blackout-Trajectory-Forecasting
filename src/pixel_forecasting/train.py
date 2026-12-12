"""Train the Anti-UAV 2D image-trajectory GRU."""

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

from src.pixel_forecasting.dataset import (
    PixelTrajectoryWindowDataset,
    PixelWindowSpec,
    load_pixel_sequences,
)
from src.pixel_forecasting.model import (
    PixelGRUForecaster,
    PixelModelConfig,
)


def set_random_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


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


def evaluate_loss(
    model: PixelGRUForecaster,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
) -> float:
    model.eval()

    total_loss = 0.0
    total_examples = 0

    with torch.no_grad():
        for batch in loader:
            context = batch["context"].to(device)
            target = batch["target"].to(device)

            prediction = model(context)
            loss = criterion(prediction, target)

            batch_size = context.shape[0]
            total_loss += float(loss.item()) * batch_size
            total_examples += batch_size

    if total_examples == 0:
        raise ValueError(
            "Validation loader produced no examples"
        )

    return total_loss / total_examples


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Train a causal 2D GRU on raw Anti-UAV image coordinates."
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
        "--sample-hz",
        type=float,
        default=20.0,
    )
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
        "--batch-size",
        type=int,
        default=128,
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=100,
    )
    parser.add_argument(
        "--learning-rate",
        type=float,
        default=1e-3,
    )
    parser.add_argument(
        "--weight-decay",
        type=float,
        default=1e-4,
    )
    parser.add_argument(
        "--hidden-size",
        type=int,
        default=64,
    )
    parser.add_argument(
        "--num-layers",
        type=int,
        default=1,
    )
    parser.add_argument(
        "--dropout",
        type=float,
        default=0.0,
    )
    parser.add_argument(
        "--context-noise-std",
        type=float,
        default=0.001,
        help=(
            "Gaussian context noise in normalized image coordinates."
        ),
    )
    parser.add_argument(
        "--context-dropout-probability",
        type=float,
        default=0.05,
    )
    parser.add_argument(
        "--minimum-context-observed-fraction",
        type=float,
        default=0.90,
    )
    parser.add_argument(
        "--early-stopping-patience",
        type=int,
        default=15,
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=2026,
    )
    parser.add_argument(
        "--num-workers",
        type=int,
        default=0,
    )
    parser.add_argument(
        "--device",
        default="auto",
    )

    args = parser.parse_args()

    if args.batch_size <= 0:
        raise ValueError("--batch-size must be positive")

    if args.epochs <= 0:
        raise ValueError("--epochs must be positive")

    if args.learning_rate <= 0:
        raise ValueError("--learning-rate must be positive")

    if args.early_stopping_patience <= 0:
        raise ValueError(
            "--early-stopping-patience must be positive"
        )

    set_random_seed(args.seed)
    device = choose_device(args.device)

    spec = PixelWindowSpec(
        sample_hz=args.sample_hz,
        context_seconds=args.context_seconds,
        horizon_seconds=args.horizon_seconds,
        stride_seconds=args.stride_seconds,
    )

    train_sequences = load_pixel_sequences(
        dataset_root=args.data_root,
        split="train",
        spec=spec,
        context_source="ground_truth",
    )
    validation_sequences = load_pixel_sequences(
        dataset_root=args.data_root,
        split="val",
        spec=spec,
        context_source="ground_truth",
    )

    train_dataset = PixelTrajectoryWindowDataset(
        sequences=train_sequences,
        spec=spec,
        minimum_context_observed_fraction=(
            args.minimum_context_observed_fraction
        ),
        context_noise_std=args.context_noise_std,
        context_dropout_probability=(
            args.context_dropout_probability
        ),
        random_seed=args.seed,
    )

    validation_dataset = PixelTrajectoryWindowDataset(
        sequences=validation_sequences,
        spec=spec,
        minimum_context_observed_fraction=(
            args.minimum_context_observed_fraction
        ),
        context_noise_std=0.0,
        context_dropout_probability=0.0,
        random_seed=args.seed,
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=device.type == "cuda",
    )
    validation_loader = DataLoader(
        validation_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=device.type == "cuda",
    )

    model_config = PixelModelConfig(
        input_size=4,
        output_size=2,
        hidden_size=args.hidden_size,
        num_layers=args.num_layers,
        horizon_steps=spec.horizon_steps,
        dropout=args.dropout,
    )

    model = PixelGRUForecaster(
        model_config
    ).to(device)

    criterion = nn.SmoothL1Loss()
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.learning_rate,
        weight_decay=args.weight_decay,
    )

    checkpoint_path = (
        args.checkpoint
        .expanduser()
        .resolve()
    )
    checkpoint_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    print(f"Device: {device}")
    print(f"Training sequences: {len(train_sequences)}")
    print(
        f"Validation sequences: "
        f"{len(validation_sequences)}"
    )
    print(f"Training windows: {len(train_dataset)}")
    print(
        f"Validation windows: "
        f"{len(validation_dataset)}"
    )
    print(
        f"Context samples: {spec.context_steps}"
    )
    print(
        f"Horizon samples: {spec.horizon_steps}"
    )

    best_validation_loss = float("inf")
    epochs_without_improvement = 0
    history: list[dict] = []

    for epoch in range(1, args.epochs + 1):
        model.train()

        total_train_loss = 0.0
        total_train_examples = 0

        for batch in train_loader:
            context = batch["context"].to(device)
            target = batch["target"].to(device)

            optimizer.zero_grad(set_to_none=True)

            prediction = model(context)
            loss = criterion(prediction, target)

            loss.backward()

            torch.nn.utils.clip_grad_norm_(
                model.parameters(),
                max_norm=1.0,
            )

            optimizer.step()

            batch_size = context.shape[0]
            total_train_loss += (
                float(loss.item())
                * batch_size
            )
            total_train_examples += batch_size

        train_loss = (
            total_train_loss
            / total_train_examples
        )

        validation_loss = evaluate_loss(
            model=model,
            loader=validation_loader,
            criterion=criterion,
            device=device,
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

        if validation_loss < best_validation_loss:
            best_validation_loss = validation_loss
            epochs_without_improvement = 0

            checkpoint = {
                "checkpoint_type": (
                    "anti_uav_pixel_gru"
                ),
                "model_config": asdict(
                    model_config
                ),
                "window_spec": asdict(spec),
                "model_state_dict": (
                    model.state_dict()
                ),
                "best_validation_loss": (
                    best_validation_loss
                ),
                "best_epoch": epoch,
                "coordinate_system": (
                    "normalized_raw_image_coordinates"
                ),
                "input_features": [
                    "relative_u_normalized",
                    "relative_v_normalized",
                    "detection_confidence",
                    "observation_mask",
                ],
                "output_features": [
                    "relative_u_normalized",
                    "relative_v_normalized",
                ],
                "training_context_source": (
                    "ground_truth_annotations"
                ),
                "random_seed": args.seed,
                "augmentation": {
                    "context_noise_std": (
                        args.context_noise_std
                    ),
                    "context_dropout_probability": (
                        args.context_dropout_probability
                    ),
                },
            }

            torch.save(
                checkpoint,
                checkpoint_path,
            )

            print(
                f"  Saved checkpoint: "
                f"{checkpoint_path}"
            )

        else:
            epochs_without_improvement += 1

        if (
            epochs_without_improvement
            >= args.early_stopping_patience
        ):
            print(
                "Early stopping after "
                f"{epochs_without_improvement} "
                "epochs without improvement."
            )
            break

    history_path = checkpoint_path.with_suffix(
        ".history.json"
    )

    with history_path.open(
        "w",
        encoding="utf-8",
    ) as handle:
        json.dump(
            {
                "best_validation_loss": (
                    best_validation_loss
                ),
                "history": history,
            },
            handle,
            indent=2,
        )

    print(f"Training history: {history_path}")


if __name__ == "__main__":
    main()