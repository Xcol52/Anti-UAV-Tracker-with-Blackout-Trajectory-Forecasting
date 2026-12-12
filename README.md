# Anti-UAV Tracking and Blackout Trajectory Forecasting

Research code for preparing UAV trajectories, evaluating motion baselines, and forecasting a target's future path when its observations become unavailable.

The project contains two forecasting workflows:

- **3D motion forecasting:** A GRU predicts future 3D positions from motion-capture trajectories. Last-position and constant-velocity baselines are available for comparison. Flights are split as complete trajectories to avoid windows from the same flight crossing splits.
- **2D Anti-UAV forecasting:** A GRU predicts future image-space target coordinates from visible observations. Evaluation supports ground-truth or detector-derived context, with ground-truth labels used as future targets.

There are also utilities for validating Anti-UAV annotations, importing detections, estimating camera motion, building canonical tracks, and evaluating and visualizing those tracks.

## Repository contents

- `src/` — data preparation, models, training, evaluation, metrics, and perception utilities.
- `tests/` — unit and behavior tests.
- `requirements.txt` — Python dependencies.
- `configs/split_manifest.json` — generated split metadata; create it locally from the 3D dataset before training or running the manifest tests.
- `data/`, `artifacts/`, and `checkpoints/` — local datasets and generated outputs. These directories are ignored by Git; small model checkpoints may be shared separately when appropriate.

Datasets and generated evaluation windows, videos, and tracking outputs are not included. Obtain and use datasets under their own license and terms.

## Setup

Python 3.10 or newer is recommended.

```bash
python -m venv .venv
```

Activate the environment:

```bash
# macOS/Linux
source .venv/bin/activate

# Windows PowerShell
.venv\Scripts\Activate.ps1
```

Install dependencies:

```bash
python -m pip install -r requirements.txt
```

PyTorch can use CUDA when available; the 3D workflow also detects Apple's MPS backend. Otherwise, the workflows can run on CPU.

## Data setup

### 3D motion-capture trajectories

Place extracted flight CSVs beneath `data/`. The loader searches recursively for files matching `**/csv_raw/mocap_*.csv`. Each CSV must contain `timestamp`, `frame`, `drone_x`, `drone_y`, and `drone_z` columns. Timestamps are interpreted as microseconds by default.

Generate the deterministic, flight-level train/validation/test manifest:

```bash
python -m src.splits --data-dir data --output configs/split_manifest.json --seed 2026
```

This manifest contains dataset-relative file paths and split assignments, not trajectory measurements. Keep it local if you do not want to publish dataset metadata.

### Anti-UAV image sequences

The pixel-forecasting workflow expects sequence directories under `data/MITANTI-UAV/train/`, `data/MITANTI-UAV/val/`, or `data/MITANTI-UAV/test/`. Each sequence directory must contain `visible.mp4` and `visible.json`.

When evaluating with detector-derived context, also provide per-sequence track CSVs under the selected tracks directory. The track-building and detection utilities accept those files as inputs; see `python -m src.perception.anti_uav.build_tracks --help` and the other utility modules for their command-line options.

## Training and evaluation

### 3D GRU

Train with the default window and model settings:

```bash
python -m src.train
```

Evaluate the saved checkpoint against the test split and classical baselines:

```bash
python -m src.evaluate --checkpoint checkpoints/gru_forecaster.pt --split test
```

Use `--help` on either module to see options, including data and manifest paths, trajectory families, and output locations. Evaluation writes a JSON summary and per-window CSV under `artifacts/evaluation/` by default.

### Anti-UAV pixel-coordinate GRU

Train and evaluate on the default dataset location:

```bash
python -m src.pixel_forecasting.train
python -m src.pixel_forecasting.evaluate --split val --context-source ground_truth
```

To evaluate with detections instead of ground-truth context, first build the track CSVs and pass `--context-source detections --tracks-root <tracks-directory>` to the evaluator.

## Tests

After generating the 3D split manifest, run:

```bash
pytest -q
```

The split-manifest tests require `configs/split_manifest.json`. Dataset-dependent training and evaluation additionally require the corresponding local dataset files.

## Evaluation notes

The 3D evaluator compares last-position and constant-velocity baselines with an optional GRU checkpoint. The pixel evaluator also reports baseline comparisons. Results depend on the dataset, split manifest, and checkpoint; no benchmark figures are claimed here. Generated metrics and per-window outputs are written locally and are not intended to be committed as raw data.
