"""Tests that complete flights remain in exactly one data split."""

import json
from collections import defaultdict
from pathlib import Path


MANIFEST_PATH = Path("configs/split_manifest.json")


def load_records() -> list[dict]:
    assert MANIFEST_PATH.exists(), (
        "Generate configs/split_manifest.json before running tests"
    )

    with MANIFEST_PATH.open("r", encoding="utf-8") as handle:
        manifest = json.load(handle)

    return manifest["flights"]


def test_flight_ids_are_unique() -> None:
    records = load_records()
    flight_ids = [record["flight_id"] for record in records]

    assert len(flight_ids) == len(set(flight_ids))


def test_every_flight_has_one_valid_split() -> None:
    records = load_records()
    allowed_splits = {"train", "validation", "test"}

    for record in records:
        assert record["split"] in allowed_splits


def test_each_mode_and_trajectory_group_has_all_splits() -> None:
    records = load_records()
    groups = defaultdict(set)

    for record in records:
        key = (record["mode"], record["trajectory"])
        groups[key].add(record["split"])

    expected = {"train", "validation", "test"}

    for group, splits in groups.items():
        assert splits == expected, (
            f"Group {group} has splits {splits}, expected {expected}"
        )