#!/usr/bin/env python3
"""Repair the swapped left-wrist and head camera streams in a LeRobot dataset.

The recording used the correct feature names but wrote the left-wrist and head
camera streams to each other's paths.  This utility swaps only those two
camera payloads and their image statistics; all frame/action indexing remains
unchanged.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

import pyarrow.parquet as pq


LEFT = "observation.images.left_wrist"
HEAD = "observation.images.head"
STAT_SUFFIXES = ("min", "max", "mean", "std", "count", "q01", "q10", "q50", "q90", "q99")


def _require_paths(root: Path) -> None:
    required = [
        root / "meta" / "stats.json",
        root / "images" / LEFT,
        root / "images" / HEAD,
        root / "videos" / LEFT,
        root / "videos" / HEAD,
    ]
    required.extend((root / "meta" / "episodes").glob("**/*.parquet"))
    missing = [str(path) for path in required if not path.exists()]
    if missing:
        raise FileNotFoundError("Missing dataset paths:\n" + "\n".join(missing))


def _swap_directories(parent: Path) -> None:
    left = parent / LEFT
    head = parent / HEAD
    temporary = parent / ".camera_path_swap.tmp"
    if temporary.exists():
        raise RuntimeError(f"Temporary swap path already exists: {temporary}")
    os.replace(left, temporary)
    try:
        os.replace(head, left)
        os.replace(temporary, head)
    except Exception:
        if temporary.exists() and not left.exists():
            os.replace(temporary, left)
        raise


def _write_json_atomically(path: Path, value: object) -> None:
    with NamedTemporaryFile("w", encoding="utf-8", dir=path.parent, delete=False) as stream:
        temporary = Path(stream.name)
        json.dump(value, stream, ensure_ascii=False, indent=4)
        stream.write("\n")
    os.replace(temporary, path)


def _swap_stats_json(path: Path) -> None:
    stats = json.loads(path.read_text(encoding="utf-8"))
    if LEFT not in stats or HEAD not in stats:
        raise KeyError(f"Expected {LEFT!r} and {HEAD!r} in {path}")
    stats[LEFT], stats[HEAD] = stats[HEAD], stats[LEFT]
    _write_json_atomically(path, stats)


def _swap_episode_stats(path: Path) -> None:
    table = pq.read_table(path)
    names = list(table.column_names)
    for suffix in STAT_SUFFIXES:
        left_name = f"stats/{LEFT}/{suffix}"
        head_name = f"stats/{HEAD}/{suffix}"
        if left_name not in names or head_name not in names:
            raise KeyError(f"Expected episode statistic columns {left_name!r} and {head_name!r} in {path}")
        left_index = names.index(left_name)
        head_index = names.index(head_name)
        left_column = table.column(left_index)
        head_column = table.column(head_index)
        table = table.set_column(left_index, left_name, head_column)
        table = table.set_column(head_index, head_name, left_column)

    with NamedTemporaryFile(dir=path.parent, suffix=".parquet", delete=False) as stream:
        temporary = Path(stream.name)
    try:
        pq.write_table(table, temporary)
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def repair_dataset(root: Path) -> None:
    root = root.resolve()
    _require_paths(root)
    _swap_directories(root / "images")
    _swap_directories(root / "videos")
    _swap_stats_json(root / "meta" / "stats.json")
    for path in sorted((root / "meta" / "episodes").glob("**/*.parquet")):
        _swap_episode_stats(path)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    args = parser.parse_args()
    repair_dataset(args.dataset)
    print(f"Repaired camera paths in {args.dataset.resolve()}")


if __name__ == "__main__":
    main()
