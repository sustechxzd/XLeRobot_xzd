#!/usr/bin/env python3
"""Create a LeRobot dataset copy whose videos are resized to a fixed resolution."""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--height", type=int, default=96)
    parser.add_argument("--width", type=int, default=128)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--encoder-threads", type=int, default=2)
    return parser.parse_args()


def run(command: list[str]) -> str:
    result = subprocess.run(command, check=True, text=True, capture_output=True)
    return result.stdout


def probe(path: Path) -> dict[str, str | int]:
    output = run(
        [
            "ffprobe",
            "-v",
            "error",
            "-select_streams",
            "v:0",
            "-show_entries",
            "stream=codec_name,pix_fmt,width,height,avg_frame_rate,nb_frames,duration",
            "-of",
            "json",
            str(path),
        ]
    )
    streams = json.loads(output).get("streams", [])
    if len(streams) != 1:
        raise RuntimeError(f"Expected one video stream in {path}, found {len(streams)}")
    return streams[0]


def transcode(task: tuple[Path, Path], width: int, height: int, encoder_threads: int) -> Path:
    source, output = task
    output.parent.mkdir(parents=True, exist_ok=True)
    run(
        [
            "ffmpeg",
            "-hide_banner",
            "-loglevel",
            "error",
            "-y",
            "-i",
            str(source),
            "-map",
            "0:v:0",
            "-an",
            "-vf",
            f"scale={width}:{height}:flags=lanczos",
            "-c:v",
            "libsvtav1",
            "-pix_fmt",
            "yuv420p",
            "-g",
            "2",
            "-crf",
            "30",
            "-preset",
            "12",
            "-svtav1-params",
            f"fast-decode=0:lp={encoder_threads}",
            "-fps_mode",
            "passthrough",
            "-movflags",
            "+faststart",
            str(output),
        ]
    )
    return output


def update_info(info_path: Path, width: int, height: int) -> list[str]:
    info = json.loads(info_path.read_text())
    video_keys: list[str] = []
    for key, feature in info["features"].items():
        if feature.get("dtype") != "video":
            continue
        video_keys.append(key)
        feature["shape"] = [height, width, 3]
        video_info = feature.setdefault("info", {})
        video_info["video.height"] = height
        video_info["video.width"] = width
        video_info["video.codec"] = "av1"
        video_info["video.pix_fmt"] = "yuv420p"
        video_info["video.g"] = 2
        video_info["video.crf"] = 30
        video_info["video.preset"] = 12
        video_info["video.fast_decode"] = 0
    info_path.write_text(json.dumps(info, ensure_ascii=False, indent=4) + "\n")
    return video_keys


def validate(
    tasks: list[tuple[Path, Path]], width: int, height: int, workers: int
) -> None:
    def validate_one(task: tuple[Path, Path]) -> None:
        source, output = task
        source_info = probe(source)
        output_info = probe(output)
        if output_info.get("width") != width or output_info.get("height") != height:
            raise RuntimeError(f"Wrong resolution for {output}: {output_info}")
        for field in ("nb_frames", "avg_frame_rate", "duration"):
            if source_info.get(field) != output_info.get(field):
                raise RuntimeError(
                    f"{field} changed for {source.name}: "
                    f"{source_info.get(field)} -> {output_info.get(field)}"
                )
        if output_info.get("codec_name") != "av1" or output_info.get("pix_fmt") != "yuv420p":
            raise RuntimeError(f"Unexpected output encoding for {output}: {output_info}")

    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(validate_one, task) for task in tasks]
        for completed, future in enumerate(as_completed(futures), start=1):
            future.result()
            if completed % 20 == 0 or completed == len(futures):
                print(f"Validated {completed}/{len(futures)} videos", flush=True)


def main() -> None:
    args = parse_args()
    source = args.source.resolve()
    output = args.output.resolve()
    building = output.with_name(output.name + ".building")

    if args.width <= 0 or args.height <= 0 or args.workers <= 0 or args.encoder_threads <= 0:
        raise ValueError("Resolution, workers, and encoder threads must be positive")
    if not (source / "meta" / "info.json").is_file():
        raise FileNotFoundError(f"Not a LeRobot dataset: {source}")
    if output.exists() or building.exists():
        raise FileExistsError(f"Output or temporary output already exists: {output}")
    if not shutil.which("ffmpeg") or not shutil.which("ffprobe"):
        raise RuntimeError("ffmpeg and ffprobe are required")

    building.mkdir(parents=True)
    try:
        for entry in source.iterdir():
            if entry.name == "videos":
                continue
            destination = building / entry.name
            if entry.is_dir():
                shutil.copytree(entry, destination)
            else:
                shutil.copy2(entry, destination)

        video_keys = update_info(building / "meta" / "info.json", args.width, args.height)
        source_videos = sorted((source / "videos").rglob("*.mp4"))
        tasks = [(path, building / path.relative_to(source)) for path in source_videos]
        if not tasks:
            raise RuntimeError(f"No MP4 videos found under {source / 'videos'}")

        print(
            f"Resizing {len(tasks)} videos from {len(video_keys)} camera streams "
            f"to {args.height}x{args.width}",
            flush=True,
        )
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            futures = [
                pool.submit(transcode, task, args.width, args.height, args.encoder_threads)
                for task in tasks
            ]
            for completed, future in enumerate(as_completed(futures), start=1):
                future.result()
                if completed % 10 == 0 or completed == len(futures):
                    print(f"Encoded {completed}/{len(futures)} videos", flush=True)

        validate(tasks, args.width, args.height, args.workers)
        os.rename(building, output)
    except BaseException:
        shutil.rmtree(building, ignore_errors=True)
        raise

    print(f"Created dataset: {output}")


if __name__ == "__main__":
    main()
