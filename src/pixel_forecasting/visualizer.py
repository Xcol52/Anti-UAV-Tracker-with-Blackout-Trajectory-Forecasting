"""Visualize one causal Anti-UAV 2D blackout forecast."""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np
import torch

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


def load_model(
    checkpoint_path: Path,
) -> tuple[
    PixelGRUForecaster,
    PixelWindowSpec,
]:
    if not checkpoint_path.is_file():
        raise FileNotFoundError(
            f"Checkpoint not found: {checkpoint_path}"
        )

    checkpoint = torch.load(
        checkpoint_path,
        map_location="cpu",
        weights_only=True,
    )

    model_config = PixelModelConfig(
        **checkpoint["model_config"]
    )
    spec = PixelWindowSpec(
        **checkpoint["window_spec"]
    )

    model = PixelGRUForecaster(
        model_config
    )
    model.load_state_dict(
        checkpoint["model_state_dict"],
        strict=True,
    )
    model.eval()

    return model, spec


def read_video_frame(
    video_path: Path,
    frame_index: int,
) -> np.ndarray:
    capture = cv2.VideoCapture(
        str(video_path)
    )

    if not capture.isOpened():
        raise RuntimeError(
            f"Could not open video: {video_path}"
        )

    capture.set(
        cv2.CAP_PROP_POS_FRAMES,
        frame_index,
    )

    success, frame = capture.read()
    capture.release()

    if not success:
        raise RuntimeError(
            f"Could not read frame {frame_index} "
            f"from {video_path}"
        )

    return cv2.cvtColor(
        frame,
        cv2.COLOR_BGR2RGB,
    )


def main() -> None:
    parser = argparse.ArgumentParser()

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
        "--sequence-id",
        required=True,
    )
    parser.add_argument(
        "--window-index",
        type=int,
        default=0,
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
        "--model",
        choices=(
            "gru",
            "last_position",
            "constant_velocity",
        ),
        default="gru",
    )
    parser.add_argument(
        "--velocity-window-seconds",
        type=float,
        default=0.5,
    )
    parser.add_argument(
        "--save",
        type=Path,
        default=None,
    )
    parser.add_argument(
        "--show",
        action=argparse.BooleanOptionalAction,
        default=True,
    )

    args = parser.parse_args()

    model, spec = load_model(
        args.checkpoint.expanduser().resolve()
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
        sequence_ids=[args.sequence_id],
    )

    dataset = PixelTrajectoryWindowDataset(
        sequences=sequences,
        spec=spec,
        minimum_context_observed_fraction=0.90,
        context_noise_std=0.0,
        context_dropout_probability=0.0,
    )

    if (
        args.window_index < 0
        or args.window_index >= len(dataset)
    ):
        raise IndexError(
            f"Window index {args.window_index} is invalid. "
            f"Valid indexes are 0 through {len(dataset) - 1}."
        )

    sample = dataset[args.window_index]

    context = sample["context"].unsqueeze(0)
    target_relative = sample["target"]
    anchor = sample["anchor"]

    with torch.no_grad():
        if args.model == "gru":
            prediction_relative = model(
                context
            )[0]

        elif args.model == "last_position":
            prediction_relative = last_position(
                context[:, :, :2],
                horizon_steps=spec.horizon_steps,
            )[0]

        else:
            prediction_relative = constant_velocity(
                context=context[:, :, :2],
                horizon_steps=spec.horizon_steps,
                sample_hz=spec.sample_hz,
                velocity_window_seconds=(
                    args.velocity_window_seconds
                ),
            )[0]

    observed_absolute = (
        sample["context"][:, :2]
        + anchor
    ).numpy()

    target_absolute = (
        target_relative
        + anchor
    ).numpy()

    prediction_absolute = (
        prediction_relative
        + anchor
    ).numpy()

    width = int(sample["image_width"])
    height = int(sample["image_height"])
    dimensions = np.asarray(
        [width, height],
        dtype=np.float64,
    )

    observed_pixels = (
        observed_absolute * dimensions
    )
    target_pixels = (
        target_absolute * dimensions
    )
    prediction_pixels = (
        prediction_absolute * dimensions
    )

    error_px = np.linalg.norm(
        prediction_pixels
        - target_pixels,
        axis=1,
    )

    ade_px = float(error_px.mean())
    fde_px = float(error_px[-1])

    blackout_frame = int(
        sample["blackout_start_frame"]
    )
    boundary_frame = max(
        0,
        blackout_frame - 1,
    )

    video_path = Path(
        sample["video_path"]
    )
    background = read_video_frame(
        video_path,
        boundary_frame,
    )

    figure, axis = plt.subplots(
        figsize=(13, 8),
    )

    axis.imshow(background)

    axis.plot(
        observed_pixels[:, 0],
        observed_pixels[:, 1],
        color="tab:blue",
        linewidth=2.5,
        label="Observed history (3 s)",
    )

    target_with_boundary = np.vstack(
        (
            observed_pixels[-1],
            target_pixels,
        )
    )

    prediction_with_boundary = np.vstack(
        (
            observed_pixels[-1],
            prediction_pixels,
        )
    )

    axis.plot(
        target_with_boundary[:, 0],
        target_with_boundary[:, 1],
        color="tab:green",
        linewidth=2.5,
        label="Expected future / ground truth",
    )

    axis.plot(
        prediction_with_boundary[:, 0],
        prediction_with_boundary[:, 1],
        color="tab:red",
        linestyle="--",
        linewidth=2.5,
        label=f"Forecast ({args.model})",
    )

    axis.scatter(
        observed_pixels[-1, 0],
        observed_pixels[-1, 1],
        color="black",
        marker="*",
        s=180,
        label="Blackout boundary",
        zorder=10,
    )

    axis.scatter(
        target_pixels[-1, 0],
        target_pixels[-1, 1],
        color="tab:green",
        s=60,
        label="Ground-truth endpoint",
    )

    axis.scatter(
        prediction_pixels[-1, 0],
        prediction_pixels[-1, 1],
        color="tab:red",
        marker="x",
        s=90,
        linewidths=2,
        label="Forecast endpoint",
    )

    axis.set_xlim(0, width)
    axis.set_ylim(height, 0)
    axis.set_xlabel("u (pixels)")
    axis.set_ylabel("v (pixels)")
    axis.set_title(
        f"Anti-UAV 2D Blackout Forecast — "
        f"{args.sequence_id}\n"
        f"Split: {args.split} | "
        f"Context: {args.context_source} | "
        f"Window: {args.window_index} | "
        f"Blackout: {sample['blackout_start_s']:.2f} s | "
        f"ADE: {ade_px:.2f} px | "
        f"FDE: {fde_px:.2f} px"
    )
    axis.legend(loc="best")
    axis.grid(True, alpha=0.25)

    figure.tight_layout()

    print(f"Sequence ID:       {args.sequence_id}")
    print(f"Context source:    {args.context_source}")
    print(f"Window index:      {args.window_index}")
    print(
        f"Blackout start:    "
        f"{sample['blackout_start_s']:.3f} s"
    )
    print(f"Model:             {args.model}")
    print(f"ADE:               {ade_px:.3f} px")
    print(f"FDE:               {fde_px:.3f} px")

    if args.save is not None:
        output_path = (
            args.save
            .expanduser()
            .resolve()
        )
        output_path.parent.mkdir(
            parents=True,
            exist_ok=True,
        )
        figure.savefig(
            output_path,
            dpi=180,
            bbox_inches="tight",
        )
        print(f"Saved:             {output_path}")

    if args.show:
        plt.show()
    else:
        plt.close(figure)


if __name__ == "__main__":
    main()