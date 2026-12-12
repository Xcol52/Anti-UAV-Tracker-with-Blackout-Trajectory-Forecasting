"""Visualize causal 3D UAV trajectory forecasts."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch


PROJECT_ROOT = Path(__file__).resolve().parent.parent

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.baselines import constant_velocity, last_position
from src.data_prep import load_manifest_split
from src.dataset import TrajectoryWindowDataset, WindowSpec
from src.model import GRUForecaster, ModelConfig


MODEL_CHOICES = ("gru", "last_position", "constant_velocity")
SPLIT_CHOICES = ("train", "validation", "test")
MODE_CHOICES = ("autonomous", "piloted")
TRAJECTORY_CHOICES = ("ellipse", "lemniscate", "trackRATM")

DEFAULT_SAMPLE_HZ = 50.0
DEFAULT_CONTEXT_SECONDS = 3.0
DEFAULT_HORIZON_SECONDS = 3.0
DEFAULT_STRIDE_SECONDS = 0.5
DEFAULT_TIMESTAMP_UNIT = "us"
DEFAULT_MAX_GAP_SECONDS = 0.1


def nonnegative_integer(value: str) -> int:
    """Parse and validate a nonnegative integer argument."""
    parsed = int(value)

    if parsed < 0:
        raise argparse.ArgumentTypeError("value must be nonnegative")

    return parsed


def build_argument_parser() -> argparse.ArgumentParser:
    """Create the command-line argument parser."""
    parser = argparse.ArgumentParser(
        description=(
            "Visualize a causal UAV trajectory forecast using an observed "
            "three-second history and a hidden three-second future."
        )
    )

    parser.add_argument(
        "--data-dir",
        type=Path,
        default=PROJECT_ROOT / "data",
        help="Root directory containing the extracted RATM data.",
    )
    parser.add_argument(
        "--manifest",
        type=Path,
        default=PROJECT_ROOT / "configs" / "split_manifest.json",
        help="Existing train/validation/test split manifest.",
    )
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=PROJECT_ROOT / "checkpoints" / "gru_forecaster.pt",
        help="GRU checkpoint. Required only when --model gru is selected.",
    )
    parser.add_argument(
        "--split",
        choices=SPLIT_CHOICES,
        default=None,
        help=(
            "Manifest split to visualize. If omitted, choose from an "
            "interactive menu."
        ),
    )
    parser.add_argument(
        "--flight-id",
        default=None,
        help=(
            "Exact flight ID. If omitted, choose a numbered flight from "
            "the selected split."
        ),
    )
    parser.add_argument(
        "--window-index",
        type=nonnegative_integer,
        default=None,
        help=(
            "Zero-based window index within the selected flight. Defaults "
            "to the first window when omitted."
        ),
    )
    parser.add_argument(
        "--model",
        choices=MODEL_CHOICES,
        default="gru",
        help="Forecasting model to visualize.",
    )
    parser.add_argument(
        "--mode",
        choices=MODE_CHOICES,
        default=None,
        help="Optional control-mode filter.",
    )
    parser.add_argument(
        "--trajectory",
        choices=TRAJECTORY_CHOICES,
        default=None,
        help="Optional trajectory-family filter.",
    )
    parser.add_argument(
        "--velocity-window-seconds",
        type=float,
        default=0.5,
        help=(
            "Amount of recent context used by the constant-velocity "
            "baseline to estimate velocity."
        ),
    )
    parser.add_argument(
        "--save",
        type=Path,
        default=None,
        metavar="PATH",
        help="Optional output image path, such as artifacts/forecast.png.",
    )
    parser.add_argument(
        "--show",
        action=argparse.BooleanOptionalAction,
        default=True,
        help=(
            "Show the interactive Matplotlib window. "
            "Use --no-show to disable it."
        ),
    )

    return parser


def choose_from_menu(
    title: str,
    options: list[tuple[str, str]],
) -> str:
    """Prompt for one value from a numbered menu."""
    if not options:
        raise ValueError(f"No options are available for {title}.")

    print(f"\n{title}")
    for number, (_, label) in enumerate(options, start=1):
        print(f"  {number}. {label}")

    while True:
        try:
            answer = input("Enter a number: ").strip()
        except EOFError as exc:
            raise RuntimeError(
                f"{title} requires a selection. Use the corresponding "
                "command-line option for non-interactive use."
            ) from exc

        try:
            choice = int(answer)
        except ValueError:
            print("Please enter one of the displayed numbers.")
            continue

        if 1 <= choice <= len(options):
            return options[choice - 1][0]

        print(
            f"Please enter a number from 1 through {len(options)}."
        )


def choose_split(split: str | None) -> str:
    """Return the requested split, prompting when it was not specified."""
    if split is not None:
        return split

    labels = {
        "train": "Training data",
        "validation": "Validation data",
        "test": "Test data",
    }
    return choose_from_menu(
        "Choose which data split to visualize:",
        [(value, labels[value]) for value in SPLIT_CHOICES],
    )


def choose_flight(
    flights: list[Any],
    flight_id: str | None,
    split: str,
    mode: str | None,
    trajectory: str | None,
) -> Any:
    """Return a requested flight, or let the user choose one by number."""
    if flight_id is not None:
        return select_flight(
            flights=flights,
            flight_id=flight_id,
            mode=mode,
            trajectory=trajectory,
            split=split,
        )

    filtered = [
        flight
        for flight in flights
        if (mode is None or flight.mode == mode)
        and (
            trajectory is None
            or flight.trajectory == trajectory
        )
    ]
    options = [
        (
            flight.flight_id,
            (
                f"{flight.flight_id} "
                f"(mode: {flight.mode}, trajectory: {flight.trajectory})"
            ),
        )
        for flight in sorted(filtered, key=lambda item: item.flight_id)
    ]
    selected_id = choose_from_menu(
        f"Choose a flight from the {split} split:",
        options,
    )
    return select_flight(
        flights=flights,
        flight_id=selected_id,
        mode=mode,
        trajectory=trajectory,
        split=split,
    )

def require_file(path: Path, description: str) -> Path:
    """Require an existing file and return its resolved path."""
    resolved = path.expanduser().resolve()

    if not resolved.is_file():
        raise FileNotFoundError(
            f"{description} does not exist or is not a file: {resolved}"
        )

    return resolved


def require_directory(path: Path, description: str) -> Path:
    """Require an existing directory and return its resolved path."""
    resolved = path.expanduser().resolve()

    if not resolved.is_dir():
        raise FileNotFoundError(
            f"{description} does not exist or is not a directory: {resolved}"
        )

    return resolved


def validate_position_scale(value: Any, source: str) -> np.ndarray:
    """Validate a three-axis normalization scale."""
    scale = np.asarray(value, dtype=np.float32)

    if scale.shape != (3,):
        raise ValueError(
            f"{source} position_scale must have shape (3,), "
            f"but got {scale.shape}."
        )

    if not np.isfinite(scale).all():
        raise ValueError(
            f"{source} position_scale contains non-finite values."
        )

    if np.any(scale <= 0):
        raise ValueError(
            f"{source} position_scale values must all be positive."
        )

    return scale


def load_gru_checkpoint(
    checkpoint_path: Path,
) -> tuple[
    GRUForecaster,
    WindowSpec,
    np.ndarray,
    str,
    float,
]:
    """Load the GRU and all preprocessing settings from its checkpoint."""
    checkpoint_path = require_file(checkpoint_path, "GRU checkpoint")

    checkpoint = torch.load(
        checkpoint_path,
        map_location="cpu",
        weights_only=True,
    )

    if not isinstance(checkpoint, dict):
        raise TypeError(
            f"Checkpoint {checkpoint_path} must contain a dictionary, "
            f"not {type(checkpoint).__name__}."
        )

    required_keys = {
        "model_config",
        "window_spec",
        "position_scale",
        "timestamp_unit",
        "max_gap_seconds",
        "model_state_dict",
    }
    missing_keys = sorted(required_keys.difference(checkpoint))

    if missing_keys:
        raise KeyError(
            f"Checkpoint {checkpoint_path} is missing required keys: "
            f"{', '.join(missing_keys)}"
        )

    if not isinstance(checkpoint["model_config"], dict):
        raise TypeError(
            "checkpoint['model_config'] must be a dictionary."
        )

    if not isinstance(checkpoint["window_spec"], dict):
        raise TypeError(
            "checkpoint['window_spec'] must be a dictionary."
        )

    model_config = ModelConfig(**checkpoint["model_config"])
    window_spec = WindowSpec(**checkpoint["window_spec"])

    position_scale = validate_position_scale(
        checkpoint["position_scale"],
        "Checkpoint",
    )

    timestamp_unit = str(checkpoint["timestamp_unit"])
    max_gap_seconds = float(checkpoint["max_gap_seconds"])

    if (
        not np.isfinite(max_gap_seconds)
        or max_gap_seconds <= 0
    ):
        raise ValueError(
            "Checkpoint max_gap_seconds must be finite and positive."
        )

    if model_config.horizon_steps != window_spec.horizon_steps:
        raise ValueError(
            "Checkpoint is internally inconsistent: "
            f"model_config.horizon_steps={model_config.horizon_steps}, "
            f"but window_spec.horizon_steps="
            f"{window_spec.horizon_steps}."
        )

    model = GRUForecaster(model_config)
    model.load_state_dict(
        checkpoint["model_state_dict"],
        strict=True,
    )
    model.to("cpu")
    model.eval()

    return (
        model,
        window_spec,
        position_scale,
        timestamp_unit,
        max_gap_seconds,
    )


def baseline_configuration() -> tuple[
    WindowSpec,
    np.ndarray,
    str,
    float,
]:
    """
    Return the default preprocessing configuration for baselines.

    Unit normalization is mathematically valid for last-position and
    constant-velocity because both baselines operate independently and
    linearly on each coordinate.
    """
    window_spec = WindowSpec(
        sample_hz=DEFAULT_SAMPLE_HZ,
        context_seconds=DEFAULT_CONTEXT_SECONDS,
        horizon_seconds=DEFAULT_HORIZON_SECONDS,
        stride_seconds=DEFAULT_STRIDE_SECONDS,
    )

    position_scale = np.ones(3, dtype=np.float32)

    return (
        window_spec,
        position_scale,
        DEFAULT_TIMESTAMP_UNIT,
        DEFAULT_MAX_GAP_SECONDS,
    )


def select_flight(
    flights: list[Any],
    flight_id: str | None,
    mode: str | None,
    trajectory: str | None,
    split: str,
) -> Any:
    """Select one exact flight after applying optional filters."""
    filtered = [
        flight
        for flight in flights
        if (mode is None or flight.mode == mode)
        and (
            trajectory is None
            or flight.trajectory == trajectory
        )
    ]

    if flight_id is None:
        if filtered:
            return filtered[0]

        filter_text = []
        if mode is not None:
            filter_text.append(f"mode={mode!r}")
        if trajectory is not None:
            filter_text.append(f"trajectory={trajectory!r}")

        details = ", ".join(filter_text) or "the selected filters"
        raise ValueError(
            f"No flights were found in split {split!r} with {details}."
        )

    matches = [
        flight
        for flight in filtered
        if flight.flight_id == flight_id
    ]

    if len(matches) == 1:
        return matches[0]

    if len(matches) > 1:
        raise ValueError(
            f"Flight ID {flight_id!r} appears more than once in "
            f"split {split!r}. Check the manifest for duplicates."
        )

    filters = []

    if mode is not None:
        filters.append(f"mode={mode!r}")

    if trajectory is not None:
        filters.append(f"trajectory={trajectory!r}")

    filter_text = ", ".join(filters) if filters else "no optional filters"

    available_ids = sorted(
        flight.flight_id for flight in filtered
    )

    available_text = (
        "\n  " + "\n  ".join(available_ids)
        if available_ids
        else "\n  <none>"
    )

    raise ValueError(
        f"Flight ID {flight_id!r} was not found in split "
        f"{split!r} with {filter_text}. "
        f"Available flights:{available_text}"
    )


def generate_prediction(
    model_name: str,
    context: torch.Tensor,
    horizon_steps: int,
    sample_hz: float,
    gru_model: GRUForecaster | None,
    velocity_window_seconds: float,
) -> torch.Tensor:
    """
    Generate a causal prediction from observed context only.

    The hidden target is deliberately not accepted by this function.
    """
    if context.ndim != 2 or context.shape[1] != 3:
        raise ValueError(
            "Context must have shape [time, 3], "
            f"but got {tuple(context.shape)}."
        )

    context_batch = context.unsqueeze(0).to(
        device="cpu",
        dtype=torch.float32,
    )

    with torch.no_grad():
        if model_name == "gru":
            if gru_model is None:
                raise RuntimeError(
                    "GRU was selected, but no GRU model was loaded."
                )

            prediction = gru_model(context_batch)

        elif model_name == "last_position":
            prediction = last_position(
                context_batch,
                horizon_steps=horizon_steps,
            )

        elif model_name == "constant_velocity":
            if (
                not np.isfinite(velocity_window_seconds)
                or velocity_window_seconds <= 0
            ):
                raise ValueError(
                    "--velocity-window-seconds must be finite "
                    "and positive."
                )

            prediction = constant_velocity(
                context=context_batch,
                horizon_steps=horizon_steps,
                sample_hz=sample_hz,
                velocity_window_seconds=velocity_window_seconds,
            )

        else:
            raise ValueError(
                f"Unsupported forecasting model: {model_name}"
            )

    expected_shape = (1, horizon_steps, 3)

    if tuple(prediction.shape) != expected_shape:
        raise ValueError(
            f"Model {model_name!r} produced shape "
            f"{tuple(prediction.shape)}; expected {expected_shape}."
        )

    if not torch.isfinite(prediction).all():
        raise ValueError(
            f"Model {model_name!r} produced non-finite predictions."
        )

    return prediction[0].cpu()


def normalized_to_absolute(
    normalized: np.ndarray,
    position_scale: np.ndarray,
    anchor: np.ndarray,
) -> np.ndarray:
    """Convert normalized relative positions to absolute meters."""
    normalized = np.asarray(normalized, dtype=np.float64)
    position_scale = np.asarray(
        position_scale,
        dtype=np.float64,
    )
    anchor = np.asarray(anchor, dtype=np.float64)

    if normalized.ndim != 2 or normalized.shape[1] != 3:
        raise ValueError(
            "Trajectory must have shape [time, 3], "
            f"but got {normalized.shape}."
        )

    if position_scale.shape != (3,):
        raise ValueError(
            "position_scale must have shape (3,), "
            f"but got {position_scale.shape}."
        )

    if anchor.shape != (3,):
        raise ValueError(
            f"anchor must have shape (3,), but got {anchor.shape}."
        )

    absolute = (
        normalized * position_scale[None, :]
        + anchor[None, :]
    )

    if not np.isfinite(absolute).all():
        raise ValueError(
            "Converted absolute trajectory contains non-finite values."
        )

    return absolute


def set_equal_3d_axes(
    axis: Any,
    trajectories: list[np.ndarray],
) -> None:
    """Apply approximately equal physical scaling to all three axes."""
    points = np.concatenate(trajectories, axis=0)

    if points.ndim != 2 or points.shape[1] != 3:
        raise ValueError(
            "Equal-axis scaling requires arrays with shape [N, 3]."
        )

    if not np.isfinite(points).all():
        raise ValueError(
            "Cannot scale plot axes using non-finite coordinates."
        )

    minimum = points.min(axis=0)
    maximum = points.max(axis=0)
    center = (minimum + maximum) / 2.0

    largest_span = float(np.max(maximum - minimum))

    if largest_span <= 0:
        largest_span = 1.0

    half_span = largest_span * 0.55

    axis.set_xlim(
        center[0] - half_span,
        center[0] + half_span,
    )
    axis.set_ylim(
        center[1] - half_span,
        center[1] + half_span,
    )
    axis.set_zlim(
        center[2] - half_span,
        center[2] + half_span,
    )
    axis.set_box_aspect((1.0, 1.0, 1.0))


def create_plot(
    observed_absolute: np.ndarray,
    target_absolute: np.ndarray,
    prediction_absolute: np.ndarray,
    metadata: dict[str, Any],
    figure: Any | None = None,
) -> Any:
    """Create the Matplotlib 3D trajectory plot."""
    try:
        import matplotlib.pyplot as plt
    except ImportError as exc:
        raise ImportError(
            "Matplotlib is required for visualization. "
            "Install it with: py -m pip install matplotlib"
        ) from exc

    if figure is None:
        figure = plt.figure(figsize=(12, 9))
    else:
        figure.clear()
    axis = figure.add_subplot(111, projection="3d")

    anchor = observed_absolute[-1]

    # Include the boundary point at the start of both future paths.
    target_with_boundary = np.vstack(
        (anchor, target_absolute)
    )
    prediction_with_boundary = np.vstack(
        (anchor, prediction_absolute)
    )

    axis.plot(
        observed_absolute[:, 0],
        observed_absolute[:, 1],
        observed_absolute[:, 2],
        color="tab:blue",
        linestyle="-",
        linewidth=2.5,
        label="Observed history (3 s)",
    )

    axis.plot(
        target_with_boundary[:, 0],
        target_with_boundary[:, 1],
        target_with_boundary[:, 2],
        color="tab:green",
        linestyle="-",
        linewidth=2.5,
        label="Expected future / ground truth (3 s)",
    )

    axis.plot(
        prediction_with_boundary[:, 0],
        prediction_with_boundary[:, 1],
        prediction_with_boundary[:, 2],
        color="tab:red",
        linestyle="--",
        linewidth=2.5,
        label=f"Forecast ({metadata['model']})",
    )

    axis.scatter(
        anchor[0],
        anchor[1],
        anchor[2],
        color="black",
        marker="*",
        s=190,
        depthshade=False,
        label="Blackout begins",
    )

    axis.text(
        anchor[0],
        anchor[1],
        anchor[2],
        "  Prediction boundary",
        color="black",
        fontsize=9,
    )

    axis.scatter(
        target_absolute[-1, 0],
        target_absolute[-1, 1],
        target_absolute[-1, 2],
        color="tab:green",
        marker="o",
        s=60,
        depthshade=False,
        label="Ground-truth endpoint",
    )

    axis.scatter(
        prediction_absolute[-1, 0],
        prediction_absolute[-1, 1],
        prediction_absolute[-1, 2],
        color="tab:red",
        marker="x",
        s=85,
        linewidths=2,
        depthshade=False,
        label="Forecast endpoint",
    )

    axis.set_xlabel("X (m)", labelpad=10)
    axis.set_ylabel("Y (m)", labelpad=10)
    axis.set_zlabel("Z (m)", labelpad=10)

    title = (
        f"UAV Trajectory Forecast — {metadata['flight_id']}\n"
        f"Mode: {metadata['mode']} | "
        f"Trajectory: {metadata['trajectory']} | "
        f"Split: {metadata['split']} | "
        f"Window: {metadata['window_index']} / "
        f"{metadata['window_count'] - 1} (Left/Right to navigate)\n"
        f"Blackout start: {metadata['blackout_start_s']:.3f} s | "
        f"Model: {metadata['model']} | "
        f"ADE: {metadata['ade_m']:.3f} m | "
        f"FDE: {metadata['fde_m']:.3f} m"
    )

    axis.set_title(title, pad=20, fontsize=12)

    set_equal_3d_axes(
        axis,
        [
            observed_absolute,
            target_absolute,
            prediction_absolute,
        ],
    )

    axis.legend(loc="best")
    axis.grid(True, alpha=0.35)
    axis.view_init(elev=24, azim=-58)

    figure.tight_layout()
    return figure


def main() -> None:
    """Run the command-line visualization workflow."""
    parser = build_argument_parser()
    args = parser.parse_args()

    data_dir = require_directory(
        args.data_dir,
        "Data directory",
    )
    manifest_path = require_file(
        args.manifest,
        "Split manifest",
    )

    gru_model: GRUForecaster | None = None

    if args.model == "gru":
        (
            gru_model,
            window_spec,
            position_scale,
            timestamp_unit,
            max_gap_seconds,
        ) = load_gru_checkpoint(args.checkpoint)

    else:
        (
            window_spec,
            position_scale,
            timestamp_unit,
            max_gap_seconds,
        ) = baseline_configuration()

    selected_split = choose_split(args.split)

    flights = load_manifest_split(
        manifest_path=manifest_path,
        data_dir=data_dir,
        split=selected_split,
        timestamp_unit=timestamp_unit,
        sample_hz=window_spec.sample_hz,
        max_gap_seconds=max_gap_seconds,
    )

    if not flights:
        raise ValueError(
            f"No flights were loaded from split {selected_split!r}."
        )

    selected_flight = choose_flight(
        flights=flights,
        flight_id=args.flight_id,
        split=selected_split,
        mode=args.mode,
        trajectory=args.trajectory,
    )

    if args.mode is not None and selected_flight.mode != args.mode:
        raise ValueError(
            f"Selected flight {selected_flight.flight_id!r} does not "
            f"match --mode={args.mode!r}."
        )

    if (
        args.trajectory is not None
        and selected_flight.trajectory != args.trajectory
    ):
        raise ValueError(
            f"Selected flight {selected_flight.flight_id!r} does not "
            f"match --trajectory={args.trajectory!r}."
        )

    dataset = TrajectoryWindowDataset(
        flights=[selected_flight],
        spec=window_spec,
        position_scale=position_scale,
    )

    window_count = len(dataset)

    window_index = args.window_index
    if window_index is None:
        window_index = 0

    if not 0 <= window_index < window_count:
        raise IndexError(
            f"Window index {window_index} is invalid for "
            f"{selected_flight.flight_id!r}. Valid indexes are "
            f"0 through {window_count - 1}. This flight contains "
            f"{window_count} forecast windows."
        )

    def render_window(index: int, figure: Any | None = None) -> Any:
        """Render one forecast window for keyboard navigation."""
        sample = dataset[index]
        context = sample["context"]
        anchor = (
            sample["anchor"]
            .detach()
            .cpu()
            .numpy()
            .astype(np.float64)
        )

        prediction_normalized = generate_prediction(
            model_name=args.model,
            context=context,
            horizon_steps=window_spec.horizon_steps,
            sample_hz=window_spec.sample_hz,
            gru_model=gru_model,
            velocity_window_seconds=args.velocity_window_seconds,
        )
        target = sample["target"]
        observed_absolute = normalized_to_absolute(
            context.detach().cpu().numpy(),
            position_scale,
            anchor,
        )
        target_absolute = normalized_to_absolute(
            target.detach().cpu().numpy(),
            position_scale,
            anchor,
        )
        prediction_absolute = normalized_to_absolute(
            prediction_normalized.detach().cpu().numpy(),
            position_scale,
            anchor,
        )

        if prediction_absolute.shape != target_absolute.shape:
            raise ValueError(
                "Prediction and target shapes do not match: "
                f"{prediction_absolute.shape} versus "
                f"{target_absolute.shape}."
            )

        error = np.linalg.norm(
            prediction_absolute - target_absolute,
            axis=1,
        )
        metadata = {
            "flight_id": selected_flight.flight_id,
            "mode": selected_flight.mode,
            "trajectory": selected_flight.trajectory,
            "split": selected_split,
            "window_index": index,
            "window_count": window_count,
            "blackout_start_s": float(sample["blackout_start_s"]),
            "model": args.model,
            "ade_m": float(error.mean()),
            "fde_m": float(error[-1]),
        }
        return create_plot(
            observed_absolute=observed_absolute,
            target_absolute=target_absolute,
            prediction_absolute=prediction_absolute,
            metadata=metadata,
            figure=figure,
        )

    print(f"Flight ID:          {selected_flight.flight_id}")
    print(f"Mode:               {selected_flight.mode}")
    print(f"Trajectory family:  {selected_flight.trajectory}")
    print(f"Split:              {selected_split}")
    print(f"Window index:       {window_index}")
    print(f"Available windows:  {window_count}")

    figure = render_window(window_index)

    def on_key(event: Any) -> None:
        nonlocal window_index
        if event.key not in {"left", "right"}:
            return
        if event.key == "left":
            window_index = (window_index - 1) % window_count
        else:
            window_index = (window_index + 1) % window_count
        render_window(window_index, figure=figure)
        figure.canvas.draw_idle()
        print(f"Showing window {window_index} of {window_count - 1}")

    figure.canvas.mpl_connect("key_press_event", on_key)

    if args.save is not None:
        output_path = args.save.expanduser().resolve()

        if not output_path.suffix:
            raise ValueError(
                "Save path must include an image extension, "
                f"such as .png or .pdf: {output_path}"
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

        print(f"Saved figure:       {output_path}")

    try:
        import matplotlib.pyplot as plt
    except ImportError as exc:
        raise ImportError(
            "Matplotlib is required for visualization. "
            "Install it with: py -m pip install matplotlib"
        ) from exc

    if args.show:
        plt.show()
    else:
        plt.close(figure)


if __name__ == "__main__":
    main()