"""Read-only playback of local LeRobot v3 mobile recordings."""
import asyncio
from datetime import datetime
import json
import logging
from pathlib import Path
import re

from aiohttp import web
import pyarrow.parquet as pq

VIEWS = ("head", "head_rgb", "left_wrist", "right_wrist")
DATASET_NAME = re.compile(r"my_dataset_mobile_(?:depth_)?(\d+(?:\.\d+)?)")


def local_file(root, path):
    resolved = path.resolve()
    if not resolved.is_relative_to(root) or not resolved.is_file():
        raise FileNotFoundError(path)
    return resolved


def part(base, row, key, extension):
    chunk, index = int(row[key + "/chunk_index"]), int(row[key + "/file_index"])
    return base / f"chunk-{chunk:03d}" / f"file-{index:03d}.{extension}"


def scan(root):
    library = []
    files = {}
    for directory in root.glob("my_dataset_mobile_*"):
        match = DATASET_NAME.fullmatch(directory.name)
        if not match or directory.is_symlink():
            continue
        try:
            info = json.loads(local_file(directory, directory / "meta/info.json").read_text())
            if not info["total_episodes"]:
                continue
            stamp = float(match[1])
            dataset = dict(name=directory.name, date=datetime.fromtimestamp(stamp).strftime("%Y-%m-%d %H:%M:%S"),
                           fps=info["fps"], episodes=[])
            for path in sorted(directory.glob("meta/episodes/chunk-*/*.parquet")):
                parquet = pq.ParquetFile(local_file(directory, path))
                columns = [k for k in parquet.schema_arrow.names if not k.startswith("stats/")]
                for row in parquet.read(columns=columns).to_pylist():
                    number = int(row["episode_index"])
                    key = f"{directory.name}/{number}"
                    data = part(directory / "data", row, "data", "parquet")
                    if not data.is_file() or not row["length"]:
                        continue
                    views = {}
                    for view in VIEWS:
                        field = "observation.images." + view
                        prefix = "videos/" + field
                        if prefix + "/file_index" not in row or info["features"][field]["shape"][-1] != 3:
                            continue
                        video = part(directory / prefix, row, prefix, "mp4")
                        if video.is_file():
                            files[key + "/" + view] = local_file(directory, video)
                            views[view] = row.get(prefix + "/from_timestamp", 0.0)
                    if views:
                        files[key + "/actions"] = local_file(directory, data)
                        dataset["episodes"].append(dict(index=number, frames=row["length"], views=views,
                                                       task=" · ".join(row.get("tasks") or [])))
            if dataset["episodes"]:
                dataset["episodes"].sort(key=lambda ep: ep["index"])
                library.append(dataset)
        except (OSError, ValueError, KeyError, TypeError, OverflowError) as exc:
            logging.warning("Skipping unavailable recording %s: %s", directory.name, exc)
    library.sort(key=lambda d: float(d["name"].split("_")[-1]), reverse=True)
    return library, files


def actions(path, number):
    table = pq.read_table(path, columns=["action", "frame_index"], filters=[("episode_index", "=", number)])
    return table.sort_by("frame_index")["action"].to_pylist()


def register(app, root):
    # Only serve files discovered from episode metadata, never a client-supplied filesystem path.
    files = {}

    async def catalog(request):
        nonlocal files
        datasets, files = await asyncio.to_thread(scan, root)
        return web.json_response(datasets)

    async def resource(request):
        params = request.match_info
        key = f"{params['dataset']}/{params['episode']}/{params['kind']}"
        path = files.get(key)
        if not path or not path.is_file() or not path.resolve().is_relative_to(root):
            raise web.HTTPNotFound()
        if params["kind"] == "actions":
            rows = await asyncio.to_thread(actions, path, int(params["episode"]))
            return web.json_response(rows)
        return web.FileResponse(path, headers={"Content-Type": "video/mp4"})

    app.router.add_get("/replay", catalog)
    app.router.add_get("/replay/{dataset}/{episode}/{kind}", resource)
