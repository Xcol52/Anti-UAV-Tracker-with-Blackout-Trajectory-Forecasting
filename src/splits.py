"""Create deterministic, leakage-resistant flight splits."""

from __future__ import annotations

import argparse
import hashlib
import json
import random
from collections import Counter, defaultdict
from pathlib import Path

from src.data_prep import discover_flights, parse_flight_metadata


def group_seed(seed: int, mode: str, trajectory: str) -> int:
    """Create a stable random seed for one metadata group."""
    value = f"{seed}:{mode}:{trajectory}".encode("utf-8")
    digest = hashlib.sha256(value).digest()
    return int.from_bytes(digest[:8], byteorder="big")


def build_manifest(
    data_dir: Path,
    seed: int,
) -> dict:
    paths = discover_flights(data_dir)

    if not paths:
        raise ValueError(f"No mocap CSV files found below {data_dir}")

    groups = defaultdict(list)
    seen_ids = set()

    for path in paths:
        flight_id, mode, trajectory = parse_flight_metadata(path)

        if flight_id in seen_ids:
            raise ValueError(f"Duplicate flight ID: {flight_id}")

        seen_ids.add(flight_id)
        groups[(mode, trajectory)].append(
            {
                "flight_id": flight_id,
                "mode": mode,
                "trajectory": trajectory,
                "path": str(path.relative_to(data_dir)),
            }
        )

    records = []

    for (mode, trajectory), group in sorted(groups.items()):
        if len(group) < 3:
            raise ValueError(
                f"Group {(mode, trajectory)} has only {len(group)} "
                "flights; at least three are required for this split"
            )

        group = sorted(group, key=lambda item: item["flight_id"])
        rng = random.Random(group_seed(seed, mode, trajectory))
        rng.shuffle(group)

        for index, record in enumerate(group):
            if index == 0:
                split = "test"
            elif index == 1:
                split = "validation"
            else:
                split = "train"

            records.append({**record, "split": split})

    records.sort(key=lambda item: item["flight_id"])
    counts = Counter(record["split"] for record in records)

    return {
        "version": 1,
        "seed": seed,
        "strategy": "stratified_by_mode_and_trajectory",
        "counts": dict(counts),
        "flights": records,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=Path("data"),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("configs/split_manifest.json"),
    )
    parser.add_argument("--seed", type=int, default=2026)
    args = parser.parse_args()

    manifest = build_manifest(args.data_dir, args.seed)

    args.output.parent.mkdir(parents=True, exist_ok=True)

    with args.output.open("w", encoding="utf-8") as handle:
        json.dump(manifest, handle, indent=2)

    print(f"Wrote split manifest to {args.output}")
    print(json.dumps(manifest["counts"], indent=2))

    for split in ("train", "validation", "test"):
        print(f"\n{split.upper()}")
        for record in manifest["flights"]:
            if record["split"] == split:
                print(
                    f"  {record['flight_id']:<28} "
                    f"{record['mode']:<11} "
                    f"{record['trajectory']}"
                )


if __name__ == "__main__":
    main()