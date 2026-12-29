"""Local-only UI. Exactly one subprocess owns cameras, robot and dataset."""
import argparse
import asyncio
from collections import deque
import errno
from http.client import HTTPConnection, HTTPException
import json
from pathlib import Path
import signal
import sys
import tempfile
import time

from aiohttp import web

if __package__:
    from . import replay
else:
    import replay

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
CAMERAS = ("head", "left_wrist", "right_wrist")
ACTIONS = {
    "idle": ("preview", "start", "manual"),
    "agent": ("stop",),
    "manual": ("stop",),
    "preview": ("stop",),
    "starting": ("stop",),
    "countdown": ("stop",),
    "aligning": ("stop",),
    "moving": ("stop",),
    "waiting": ("stop",),
    "recording": ("finish", "stop"),
    "paused": ("finish", "stop"),
    "resetting": ("stop",),
    "review": ("keep", "discard", "stop"),
    "saving": (),
    "stopping": (),
}


class Studio:
    def __init__(self, initial_state=None):
        self.initial_state = initial_state
        self.process = self.reader = self.folder = None
        self.logs = deque(maxlen=65)
        self.state = {"phase": "idle"}
        self.lock = asyncio.Lock()
        self.session = 0
        self.agent_state = {}
        self.snapshots = {}
        self.stop_requested = False

        self.preview_proc = self.preview_dir = self.preview_timer = None
        self.preview_started = 0.

    async def close_preview(self):
        if self.preview_timer:
            self.preview_timer.cancel()
            self.preview_timer = None
        if self.preview_proc:
            if self.preview_proc.returncode is None:
                try:
                    self.preview_proc.terminate()
                except ProcessLookupError:
                    pass
            await self.preview_proc.wait()
            self.preview_proc = None
        if self.preview_dir:
            self.preview_dir.cleanup()
            self.preview_dir = None

    async def expire_preview(self, token):
        async with self.lock:
            if self.preview_timer is token:
                await self.close_preview()

    async def live_frame(self, request):
        # Start only for a visible dashboard. Serialize with every hardware launch.
        async with self.lock:
            if self.process or self.state["phase"] != "idle":
                return web.Response(status=409)
            now = time.monotonic()
            if self.preview_proc and self.preview_proc.returncode is not None:
                await self.close_preview()
                return web.Response(status=503)
            if not self.preview_proc:
                self.preview_dir = tempfile.TemporaryDirectory(prefix="xle-head-")
                self.preview_started = now
                self.preview_proc = await asyncio.create_subprocess_exec(
                    sys.executable, str(HERE / "head_preview.py"), self.preview_dir.name,
                    cwd=ROOT, stdin=asyncio.subprocess.DEVNULL, start_new_session=True)
            if self.preview_timer:
                self.preview_timer.cancel()
            timer = asyncio.get_running_loop().call_later(
                2, lambda: asyncio.create_task(self.expire_preview(timer)))
            self.preview_timer = timer
            path = Path(self.preview_dir.name) / "head.jpg"
            if not path.exists():
                if now - self.preview_started < 10:
                    return web.Response(status=202)
            else:
                stamp = path.stat().st_mtime
                if time.time() - stamp < 1:
                    return web.Response(body=path.read_bytes(), content_type="image/jpeg",
                                        headers={"X-Captured": str(int(stamp * 1000))})
            await self.close_preview()
            return web.Response(status=503)

    async def launch(self, mode, options):
        await self.close_preview()
        self.folder = tempfile.TemporaryDirectory(prefix="xlerobot-recording-")
        args = [sys.executable, "-u", str(HERE / "worker.py"), mode, self.folder.name]
        if self.initial_state:
            args.extend(["--initial-state", self.initial_state])
        if mode == "agent" and options["automatic"]:
            args.append("--automatic")
        if mode == "motion":
            args.extend(["--dataset", options["dataset"], "--episode", str(options["episode"]),
                         "--speed", str(options["speed"])])
        if mode == "start":
            args.extend(["--episodes", str(options["episodes"]), "--seconds", str(options["seconds"])])
            if options["task"]:
                args.append("--task=" + options["task"])
        self.process = await asyncio.create_subprocess_exec(
            *args, cwd=ROOT, stdin=asyncio.subprocess.PIPE, stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.STDOUT, start_new_session=True,
        )
        self.stop_requested = False
        self.session += 1
        self.logs.clear()
        self.state = {"phase": "starting", "mode": mode, "session": self.session}
        if mode == "motion":
            self.state.update(source=options["dataset"], episode=options["episode"], speed=options["speed"])
        if mode == "agent":
            self.snapshots.clear()
            self.agent_state = {"session": self.session, "stage": "starting", "views": [], "events": [],
                                "message": "正在初始化技能", "automatic": options["automatic"]}
        self.reader = asyncio.create_task(self.watch())

    async def watch(self):
        proc = self.process
        async for raw in proc.stdout:
            line = raw.decode(errors="replace").strip()
            if line.startswith("@studio "):
                event = json.loads(line[8:])
                if self.state["phase"] == "stopping":
                    event.pop("phase", None)
                if self.state["mode"] == "agent" and "agent" in event:
                    update = event.pop("agent")
                    for i, view in enumerate(update["views"]):
                        for name in [f"view{i}.jpg"] + ([f"mask{i}.png"] if view.get("found") else []):
                            if name not in self.snapshots:
                                self.snapshots[name] = (Path(self.folder.name) / name).read_bytes()
                    self.agent_state.update(update)
                self.state.update(event)
            elif line:
                self.logs.append(line[:600])
                print(line, flush=True)
        code = await proc.wait()
        if code and not self.stop_requested:
            self.state.setdefault("error", self.logs[-1] if self.logs else f"进程退出 ({code})")
        if self.state["mode"] == "agent" and self.agent_state["stage"] not in ("success", "handover", "cancelled"):
            self.agent_state.update(stage="cancelled" if self.stop_requested else "handover",
                                    message=self.state.get("error", "任务已停止"))
        self.state.update(phase="idle", tracked=False, pending=False)
        self.process = None
        self.folder.cleanup()
        self.folder = None

    def stop(self):
        if self.process and self.process.returncode is None and self.state["phase"] != "stopping":
            self.stop_requested = True
            self.state["phase"] = "stopping"
            if self.state["mode"] in ("motion", "agent"):
                self.process.stdin.close()
            else:
                self.process.send_signal(signal.SIGINT)

    async def motion(self, request):
        if request.headers.get("Origin") != "http://" + request.host:
            raise web.HTTPForbidden()
        ws = web.WebSocketResponse(max_msg_size=1024)
        await ws.prepare(request)
        agent = request.path == "/agent/run"
        proc = None
        try:
            data = await ws.receive_json(timeout=5)
            async with self.lock:
                if agent:
                    if (not isinstance(data, dict) or data.get("confirmed") is not True
                            or type(data.get("automatic")) is not bool):
                        raise ValueError("任务启动参数无效")
                elif (not isinstance(data, dict) or data.get("confirmed") is not True
                        or not isinstance(data.get("dataset"), str)
                        or not replay.DATASET_NAME.fullmatch(data["dataset"])
                        or type(data.get("episode")) is not int or data["episode"] < 0
                        or type(data.get("speed")) not in (float, int) or data["speed"] not in (0.5, 1.0)):
                    raise ValueError("实机回放参数无效")
                if self.process or self.state["phase"] != "idle" or data.get("session") != self.session:
                    raise ValueError("工作台状态已变化，请先结束其他会话")
                await self.launch("agent" if agent else "motion", data)
                proc = self.process
            await ws.send_str("ready")
            while self.process is proc and not proc.stdin.is_closing():
                msg = await ws.receive(timeout=0.6)
                if self.process is not proc or proc.stdin.is_closing():
                    break
                if agent and msg.type == web.WSMsgType.TEXT and msg.data == "approve":
                    if self.agent_state.get("stage") == "approval":
                        (Path(self.folder.name) / "approved").touch()
                    continue
                if msg.type != web.WSMsgType.TEXT or msg.data != "pulse":
                    break
                proc.stdin.write(f"{time.monotonic()}\n".encode())
                await proc.stdin.drain()
        except (ValueError, TypeError) as exc:
            await ws.send_json({"error": str(exc)})
        except (TimeoutError, ConnectionError):
            pass
        finally:
            if proc is not None and self.process is proc:
                self.stop()
            await ws.close()
        return ws

    async def shutdown(self, app):
        async with self.lock:
            await self.close_preview()
        if self.state["phase"] != "saving":
            self.stop()
        elif self.process:
            self.process.stdin.close()
        if self.reader:
            await self.reader

    async def command(self, request):
        try:
            data = await request.json()
        except ValueError:
            raise web.HTTPBadRequest(text="无效请求") from None
        if not isinstance(data, dict):
            raise web.HTTPBadRequest(text="无效请求")
        async with self.lock:
            phase = self.state["phase"]
            action = data.get("action")
            if action == "stop" and self.state.get("mode") in ("motion", "agent", "manual") and self.process:
                self.stop()
                return web.json_response({"ok": True})
            if (action not in ACTIONS[phase] or data.get("session") != self.session
                    or data.get("revision", 0) != self.state.get("revision", 0)):
                raise web.HTTPConflict(text="状态已更新，请重试")
            if action in ("preview", "start", "manual"):
                if action == "manual" and data.get("confirmed") is not True:
                    raise web.HTTPBadRequest(text="请确认启动人工遥操作")
                if action == "start":
                    if (type(data.get("episodes")) is not int or not 1 <= data["episodes"] <= 110
                            or type(data.get("seconds")) is not int or not 1 <= data["seconds"] <= 60
                            or not isinstance(data.get("task"), str) or len(data["task"]) > 500
                            or "\0" in data["task"]):
                        raise web.HTTPBadRequest(text="请检查录制参数")
                await self.launch(action, data)
            elif action == "stop":
                self.stop()
            else:
                if action == "finish" and not self.state.get("frames"):
                    raise web.HTTPConflict(text="还没有可保存的帧")
                if self.state.get("pending"):
                    raise web.HTTPConflict(text="指令正在处理")
                self.process.stdin.write(f"{data['revision']} {action}\n".encode())
                await self.process.stdin.drain()
                self.state["pending"] = True
        return web.json_response({"ok": True})

    def frame(self, name):
        if self.folder and name in CAMERAS:
            path = Path(self.folder.name) / f"{name}.jpg"
            if path.exists() and time.time() - path.stat().st_mtime < 1.5:
                return path

    async def image(self, request):
        path = self.frame(request.match_info["name"])
        if not path:
            raise web.HTTPNotFound()
        return web.Response(body=path.read_bytes(), content_type="image/jpeg")

    async def status(self, request):
        return web.json_response({**self.state, "session": self.session, "logs": list(self.logs),
                                  "cameras": [name for name in CAMERAS if self.frame(name)]})


def create_app(port, studio):
    origins = {f"127.0.0.1:{port}", f"localhost:{port}"}

    @web.middleware
    async def local_only(request, handler):
        if request.host not in origins or request.headers.get("Sec-Fetch-Site") == "cross-site":
            raise web.HTTPForbidden()
        if request.method == "POST" and (request.headers.get("Origin") != "http://" + request.host
                                         or request.content_type != "application/json"):
            raise web.HTTPForbidden()
        response = await handler(request)
        response.headers.update({"Cache-Control": "no-store", "X-Frame-Options": "DENY",
                                 "Cross-Origin-Resource-Policy": "same-origin"})
        return response

    app = web.Application(middlewares=[local_only], client_max_size=4096)
    async def index(request):
        return web.FileResponse(HERE / "index.html")

    async def player_script(request):
        return web.FileResponse(HERE / "replay.js")

    async def agent_page(request):
        return web.FileResponse(HERE / "agent.html")

    async def agent_state(request):
        active = studio.state.get("mode") == "agent" and studio.process is not None
        return web.json_response({**studio.agent_state, "active": active,
                                  "busy": studio.process is not None,
                                  "stopping": active and studio.stop_requested, "studioSession": studio.session})

    async def snapshot(request):
        name = request.match_info["name"]
        if name not in studio.snapshots or str(studio.agent_state.get("session")) != request.query.get("run"):
            raise web.HTTPNotFound()
        return web.Response(body=studio.snapshots[name],
                            content_type="image/png" if name.endswith(".png") else "image/jpeg")

    app.router.add_get("/agent", agent_page)
    app.router.add_get("/agent/status", agent_state)
    app.router.add_get("/agent/live.jpg", studio.live_frame)
    app.router.add_get("/agent/run", studio.motion)
    app.router.add_get("/agent/image/{name}", snapshot)
    app.router.add_get("/takeover", index)
    replay.register(app, ROOT / "XLeVR")
    app.router.add_get("/replay.js", player_script)
    app.router.add_get("/", index)
    app.router.add_get("/status", studio.status)
    app.router.add_get("/motion", studio.motion)
    app.router.add_get("/camera/{name}", studio.image)
    app.router.add_post("/command", studio.command)
    app.on_shutdown.append(studio.shutdown)
    return app


def studio_running(port):
    connection = HTTPConnection("127.0.0.1", port, timeout=1)
    try:
        connection.request("GET", "/status")
        response = connection.getresponse()
        if response.status != 200:
            return False
        status = json.loads(response.read(512 * 1024))
        return (isinstance(status, dict) and status.get("phase") in ACTIONS
                and {"session", "logs", "cameras"} <= status.keys())
    except (OSError, HTTPException, ValueError, TypeError):
        return False
    finally:
        connection.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--initial-state", type=str)
    args = parser.parse_args()
    try:
        web.run_app(create_app(args.port, Studio(args.initial_state)), host="127.0.0.1",
                    port=args.port, access_log=None)
    except OSError as exc:
        if exc.errno != errno.EADDRINUSE:
            raise
        if studio_running(args.port):
            print(f"XLeRobot 录制工作台已在运行，请直接打开 http://127.0.0.1:{args.port}")
        else:
            print(f"127.0.0.1:{args.port} 已被占用，未确认是录制工作台。请用 --port 指定其他端口。")
