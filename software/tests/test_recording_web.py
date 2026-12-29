"""Use fake hardware and real local LeRobot writers. No motors, cameras or uploads."""
import asyncio
import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace
import threading
from unittest.mock import Mock

from aiohttp.test_utils import TestClient, TestServer
import numpy as np
import pytest

from software.recording_web.server import Studio, create_app


def test_local_api_rejects_untrusted_or_stale_commands():
    async def exercise():
        studio = Studio()
        server = TestServer(create_app(8765, studio))
        async with TestClient(server) as client:
            headers = {"Host": "127.0.0.1:8765"}
            request = {"action": "start", "session": 0, "revision": 0}
            assert (await client.post("/command", json=request, headers=headers)).status == 403
            headers["Origin"] = "http://127.0.0.1:8765"
            assert (await client.post("/command", json=request, headers=headers)).status == 400
            request.update(action="keep")
            assert (await client.post("/command", json=request, headers=headers)).status == 409
            studio.state.update(phase="review", revision=4)
            assert (await client.post("/command", json=request, headers=headers)).status == 409
            assert (await client.get("/camera/not_a_camera", headers=headers)).status == 404
            assert (await client.get("/status", headers=headers)).status == 200
    asyncio.run(exercise())


@pytest.fixture
def mobile():
    script = Path(__file__).resolve().parents[1] / "examples/8_vr_teleop_with_dataset_recording_mobile.py"
    spec = importlib.util.spec_from_file_location("mobile_test", script)
    mobile = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mobile)
    return mobile


def test_serial_permission_message(mobile, tmp_path):
    left = tmp_path / "usb-1a86_USB_Single_Serial_5B79018582-if00"
    right = tmp_path / "usb-1a86_USB_Single_Serial_5B8E113983-if00"
    left.touch()
    right.touch()
    mobile.os = SimpleNamespace(access=lambda path, mode: path == right, R_OK=4, W_OK=2, getuid=lambda: 1000)
    with pytest.raises(PermissionError) as exc:
        mobile.mobile_bus_ports(tmp_path)
    assert f"sudo setfacl -m u:1000:rw {left}" in str(exc.value)
    assert str(right) not in str(exc.value)


@pytest.mark.parametrize("manual", [False, True])
def test_web_recording_discards_then_saves_locally(tmp_path, monkeypatch, mobile, manual):
    # 模拟设备不应依赖本机串口连接或权限。
    mobile.mobile_bus_ports = lambda: {}
    monkeypatch.chdir(tmp_path)
    mobile.NR_OF_EPISODES = mobile.BASE.NR_OF_EPISODES = 1
    mobile.EPISODE_LEN = mobile.BASE.EPISODE_LEN = 10
    upload = Mock()
    monkeypatch.setattr(mobile.LeRobotDataset, "push_to_hub", upload)
    robot = Mock()
    robot._cameras_ft = {name: (96, 128, 3) for name in ("head", "left_wrist", "right_wrist")}
    mobile.XLerobot2Wheels = lambda config: robot
    mobile.load_original_state = lambda path: ("test", {})
    mobile.move_robot_to_original_state = Mock()
    mobile.read_camera_observations = lambda *_: (
        {name: np.zeros(shape, np.uint8) for name, shape in robot._cameras_ft.items()}, [])
    mobile.get_vr_base_action = lambda *a, **kw: {}
    mobile.read_base_observation = lambda r: dict.fromkeys(mobile.BASE_FEATURE_NAMES, 0.0)

    done = threading.Event()

    class Monitor:
        config = SimpleNamespace(https_port=8443)
        vr_server = SimpleNamespace(latest_pair=None)

        def initialize(self):
            return True

        async def start_monitoring(self):
            done.wait(30)

    class Arm(Mock):
        def __init__(self, mapping, *args, **kwargs):
            super().__init__()
            values = {f"{motor}.pos": 0.0 for motor in mapping.values()}
            self.p_control_action = Mock(return_value=(values, values))
            self.handle_vr_input = Mock()
            self.restore_initial_target = Mock()
            self.reset_tracking_reference = Mock()

    mobile.VRMonitor = Monitor
    mobile.SimpleTeleopArm = Arm
    mobile.MobileTracking = lambda *a: SimpleNamespace(read=lambda pair: {"left": None, "right": None})
    decisions = iter(["discard", "keep"])
    panel = Mock()
    phases = []

    def update(phase, **data):
        phases.append(phase)
        if phase == "manual" and robot.send_action.called:
            raise KeyboardInterrupt
        assert len(phases) < 500
        panel.phase = phase
        if phase == "recording":
            panel.frames = data["frames"]

    def command():
        if panel.phase == "review":
            return next(decisions)
        if panel.phase == "recording" and panel.frames == 5 and "review" not in phases:
            return "finish"

    panel.update.side_effect = update
    panel.command.side_effect = command
    try:
        mobile.main([], panel=panel, manual=manual)
    finally:
        done.set()
    robot.connect.assert_called_once_with(restore_only=True)
    robot.disconnect.assert_called_once()
    upload.assert_not_called()
    if manual:
        robot.send_action.assert_called_once()
        assert not list(tmp_path.glob("my_dataset*"))
        return
    info = json.loads(next(tmp_path.glob("*/meta/info.json")).read_text())
    assert (info["total_episodes"], info["total_frames"]) == (1, 10)
    assert len(list(tmp_path.rglob("*.mp4"))) == 3
    assert phases.count("review") == 2


def test_replay_selects_episode_and_only_serves_its_files(tmp_path):
    import pyarrow as pa
    import pyarrow.parquet as pq
    from aiohttp import web
    from software.recording_web import replay

    root = tmp_path / "my_dataset_mobile_1798545905.1"
    prefix = "videos/observation.images.head"
    video = root / prefix / "chunk-000/file-003.mp4"
    data = root / "data/chunk-000/file-000.parquet"
    meta = root / "meta/episodes/chunk-000/file-000.parquet"
    for path in (video, data, meta):
        path.parent.mkdir(parents=True)
    video.write_bytes(b"test-video")
    (root / "meta/info.json").write_text(json.dumps({
        "total_episodes": 2, "fps": 30,
        "features": {"observation.images.head": {"shape": [480, 640, 3]}},
    }))
    pq.write_table(pa.Table.from_pylist([
        {"episode_index": i, "length": 2, "data/chunk_index": 0, "data/file_index": 0,
         prefix + "/chunk_index": 0, prefix + "/file_index": 3,
         prefix + "/from_timestamp": i * 2 / 30} for i in [0, 1]
    ]), meta)
    pq.write_table(pa.table({"episode_index": [0, 1, 1], "frame_index": [0, 1, 0],
                             "action": [[0] * 14, [2] * 14, [1] * 14]}), data)

    async def exercise():
        app = web.Application()
        replay.register(app, tmp_path)
        async with TestClient(TestServer(app)) as client:
            catalog = await (await client.get("/replay")).json()
            assert catalog[0]["episodes"][1]["views"]["head"] == 2 / 30
            base = f"/replay/{root.name}/1/"
            assert await (await client.get(base + "actions")).json() == [[1] * 14, [2] * 14]
            response = await client.get(base + "head", headers={"Range": "bytes=0-3"})
            assert response.status == 206 and await response.read() == b"test"
            assert (await client.get(base + "other")).status == 404
            assert (await client.get(f"/replay/{root.name}/3/head")).status == 404

    asyncio.run(exercise())
