#!/usr/bin/env python3
"""Create a LeRobot v3 dataset without the two head-motor vector dimensions.

The source dataset is never modified. Canonical data/video copying and global
statistics recomputation are delegated to LeRobot's dataset APIs.
"""

from __future__ import annotations

import argparse
from copy import deepcopy
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

from lerobot.datasets import LeRobotDataset, modify_features, recompute_stats


VECTOR_FEATURES = ("action", "observation.state")
HEAD_JOINT_NAMES = ("head_motor_1.pos", "head_motor_2.pos")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--repo-id", default="local/my_dataset_merged_no_head")
    return parser.parse_args()


def replacement_feature(dataset: LeRobotDataset, feature_name: str) -> tuple[np.ndarray, dict, list[int]]:
    feature_info = deepcopy(dataset.meta.features[feature_name])
    names = feature_info.get("names")
    if not names:
        raise ValueError(f"{feature_name!r} does not define dimension names")

    missing = [name for name in HEAD_JOINT_NAMES if name not in names]
    if missing:
        raise ValueError(f"{feature_name!r} is missing head dimensions: {missing}")

    keep_indices = [index for index, name in enumerate(names) if name not in HEAD_JOINT_NAMES]
    values = np.asarray(dataset.hf_dataset.with_format("numpy")[feature_name], dtype=np.float32)
    if values.ndim != 2 or values.shape[1] != len(names):
        raise ValueError(
            f"Unexpected {feature_name!r} array shape {values.shape}; expected (*, {len(names)})"
        )

    values = values[:, keep_indices]
    # LeRobot's feature copier assigns one value per DataFrame row. Keep the
    # outer array one-dimensional so pandas stores each 12-D vector as a cell.
    row_values = np.empty(values.shape[0], dtype=object)
    row_values[:] = list(values)
    feature_info["shape"] = [len(keep_indices)]
    feature_info["names"] = [names[index] for index in keep_indices]
    return row_values, feature_info, keep_indices


def trim_episode_stats(root: Path, keep_indices: dict[str, list[int]]) -> None:
    """Trim per-episode vector statistics copied by LeRobot's feature API."""
    for parquet_path in sorted((root / "meta" / "episodes").glob("*/*.parquet")):
        table = pq.read_table(parquet_path)
        for feature_name, indices in keep_indices.items():
            prefix = f"stats/{feature_name}/"
            for column_index, column_name in enumerate(table.column_names):
                if not column_name.startswith(prefix) or column_name.endswith("/count"):
                    continue
                field = table.schema.field(column_index)
                values = table.column(column_index).combine_chunks().to_pylist()
                trimmed = [
                    [value[index] for index in indices] if value is not None else None
                    for value in values
                ]
                table = table.set_column(column_index, field, pa.array(trimmed, type=field.type))
        pq.write_table(table, parquet_path, compression="snappy", use_dictionary=True)


def validate_dataset(root: Path, repo_id: str, expected_frames: int, expected_episodes: int) -> None:
    dataset = LeRobotDataset(repo_id, root=root, video_backend="pyav")
    if dataset.num_frames != expected_frames or dataset.num_episodes != expected_episodes:
        raise ValueError(
            "Dataset size changed: "
            f"frames={dataset.num_frames}/{expected_frames}, "
            f"episodes={dataset.num_episodes}/{expected_episodes}"
        )

    for feature_name in VECTOR_FEATURES:
        info = dataset.meta.features[feature_name]
        if list(info["shape"]) != [12] or len(info["names"]) != 12:
            raise ValueError(f"Invalid {feature_name!r} metadata: {info}")
        if any(name in info["names"] for name in HEAD_JOINT_NAMES):
            raise ValueError(f"Head dimension remains in {feature_name!r}")
        for stat_name, value in dataset.meta.stats[feature_name].items():
            if stat_name != "count" and np.asarray(value).shape != (12,):
                raise ValueError(
                    f"Invalid global stat shape for {feature_name}/{stat_name}: {np.asarray(value).shape}"
                )

    row_count = 0
    for parquet_path in sorted((root / "data").glob("*/*.parquet")):
        table = pq.read_table(parquet_path, columns=list(VECTOR_FEATURES))
        row_count += table.num_rows
        for feature_name in VECTOR_FEATURES:
            lengths = pc.list_value_length(table[feature_name].combine_chunks())
            length_range = pc.min_max(lengths).as_py()
            if length_range != {"min": 12, "max": 12}:
                raise ValueError(f"Invalid vectors in {parquet_path}: {feature_name}={length_range}")
    if row_count != expected_frames:
        raise ValueError(f"Parquet row count changed: {row_count}/{expected_frames}")

    for parquet_path in sorted((root / "meta" / "episodes").glob("*/*.parquet")):
        table = pq.read_table(parquet_path)
        for feature_name in VECTOR_FEATURES:
            prefix = f"stats/{feature_name}/"
            for column_name in table.column_names:
                if not column_name.startswith(prefix) or column_name.endswith("/count"):
                    continue
                lengths = pc.list_value_length(table[column_name].combine_chunks())
                length_range = pc.min_max(lengths).as_py()
                if length_range != {"min": 12, "max": 12}:
                    raise ValueError(
                        f"Invalid episode stats in {parquet_path}: {column_name}={length_range}"
                    )


def main() -> None:
    args = parse_args()
    source_root = args.source.resolve()
    output_root = args.output.resolve()
    building_root = output_root.with_name(f"{output_root.name}.building")

    if not source_root.is_dir():
        raise FileNotFoundError(source_root)
    if output_root.exists():
        raise FileExistsError(f"Output already exists: {output_root}")
    if building_root.exists():
        raise FileExistsError(f"Incomplete build directory already exists: {building_root}")

    source = LeRobotDataset("local/my_dataset_merged", root=source_root, video_backend="pyav")
    expected_frames = source.num_frames
    expected_episodes = source.num_episodes

    replacements: dict[str, tuple[np.ndarray, dict]] = {}
    keep_indices: dict[str, list[int]] = {}
    for feature_name in VECTOR_FEATURES:
        values, feature_info, indices = replacement_feature(source, feature_name)
        replacements[feature_name] = (values, feature_info)
        keep_indices[feature_name] = indices

    # modify_features supports adding/removing whole features but not replacing
    # dimensions within a vector. Hide the two source feature declarations only
    # in memory so the official API can rewrite those columns in one pass.
    original_features = source.meta.info.features
    source.meta.info.features = {
        name: info for name, info in original_features.items() if name not in VECTOR_FEATURES
    }
    try:
        modified = modify_features(
            source,
            add_features=replacements,
            output_dir=building_root,
            repo_id=args.repo_id,
        )
    finally:
        source.meta.info.features = original_features

    trim_episode_stats(building_root, keep_indices)

    # The feature-copy API preserves existing stats. Recompute numeric global
    # stats from the rewritten Parquet files with LeRobot's official routine.
    recompute_stats(modified, skip_image_video=True)
    validate_dataset(building_root, args.repo_id, expected_frames, expected_episodes)
    building_root.rename(output_root)

    print(f"Created: {output_root}")
    print(f"Episodes: {expected_episodes}")
    print(f"Frames: {expected_frames}")
    print("action: 14 -> 12")
    print("observation.state: 14 -> 12")


if __name__ == "__main__":
    main()
