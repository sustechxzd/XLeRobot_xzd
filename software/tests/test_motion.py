import asyncio
import os
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
from aiohttp.test_utils import TestClient, TestServer

from software.recording_web import motion, server


def test_link_stops_on_eof_and_timeout(monkeypatch):
    fd, write = os.pipe()
    try:
        link = motion.Link(fd)
        monkeypatch.setattr(motion, "time", SimpleNamespace(monotonic=lambda: 10))
        os.write(write, b"9.9\n")
        link.check()
        os.write(write, b"9.0\n")
        with pytest.raises(InterruptedError):
            link.check()
    finally:
        os.close(write)
        os.close(fd)
    fd, write = os.pipe()
    os.close(write)
    try:
        with pytest.raises(InterruptedError):
            motion.Link(fd).check()
    finally:
        os.close(fd)


@pytest.mark.parametrize("failure", [None, "stop", "feedback", "bad_pose", "stale"])
def test_execution(monkeypatch, failure):
    robot = Mock()
    robot.left_arm_motors = [k[:-4] for k in motion.JOINTS[:6]]
    robot.right_arm_motors = [k[:-4] for k in motion.JOINTS[6:]]
    robot.base_motors = ["base_left_wheel", "base_right_wheel"]
    robot.is_calibrated = True
    for bus in [robot.bus1, robot.bus2]:
        bus.read.side_effect = lambda field, name, **kw: int(field == "Operating_Mode" and name.startswith("base"))
        bus.sync_read.side_effect = lambda field, names, **kw: dict.fromkeys(names, 0.)
    if failure == "stale":
        robot.bus2.sync_read.side_effect = lambda field, names, **kw: dict.fromkeys(names, int(field == "Goal_Velocity"))
    now = [0.]
    monkeypatch.setattr(motion, "time", SimpleNamespace(monotonic=lambda: now[0]))
    rows = np.zeros((3, 14))
    rows[:, 0] = 25 if failure == "bad_pose" else 2
    rows[0, 12] = .1
    rows[1, 13] = -30
    link = Mock()

    def wait(deadline):
        now[0] = deadline
        if robot.send_action.call_count == 62:
            if failure == "stop":
                raise InterruptedError()
            if failure == "feedback":
                robot.bus2.sync_read.side_effect = ConnectionError()

    link.wait.side_effect = wait
    if failure:
        with pytest.raises({"stop": InterruptedError, "feedback": ConnectionError, "bad_pose": RuntimeError, "stale": RuntimeError}[failure]):
            motion.execute(robot, rows, .5, Mock(), link)
    else:
        motion.execute(robot, rows, .5, Mock(), link)
        sent = [c.args[0] for c in robot.send_action.call_args_list[-3:]]
        assert sent[0]["x.vel"] == .05 and sent[1]["theta.vel"] == -15
        assert sent[1]["left_arm_shoulder_pan.pos"] == 2
        assert now[0] == pytest.approx(2.2)
    if failure == "stale":
        robot.bus1.enable_torque.assert_not_called()
    elif failure == "bad_pose":
        robot.bus1.enable_torque.assert_not_called()
        robot.send_action.assert_not_called()
    else:
        assert robot.stop_base.call_count == 2
        assert robot.bus2.disable_torque.call_count == 8
    robot.bus1.disconnect.assert_called_once_with(disable_torque=False)
    robot.bus2.disconnect.assert_called_once_with(disable_torque=False)


def test_ws_only_allows_confirmed_idle_session_and_stops_on_disconnect():
    async def scenario():
        studio = server.Studio()
        writer = Mock()
        writer.is_closing.return_value = False
        writer.drain = lambda: asyncio.sleep(0)
        proc = SimpleNamespace(stdin=writer, returncode=None)

        async def fake_launch(mode, data):
            studio.process = proc
            studio.state.update(mode=mode, phase="starting")

        studio.launch = fake_launch
        headers = {"Host": "127.0.0.1:8765", "Origin": "http://127.0.0.1:8765"}
        args = dict(confirmed=True, dataset="my_dataset_mobile_123.5", episode=0, speed=0.5, session=0)
        async with TestClient(TestServer(server.create_app(8765, studio))) as client:
            for invalid in [dict(confirmed=False), dict(dataset="../foo"), dict(session=9), dict(speed=2)]:
                async with client.ws_connect("/motion", headers=headers) as ws:
                    await ws.send_json({**args, **invalid})
                    assert "error" in await ws.receive_json()
                    assert studio.process is None
            async with client.ws_connect("/motion", headers=headers) as ws:
                await ws.send_json(args)
                assert await ws.receive_str() == "ready"
                await ws.send_str("pulse")
                await ws.send_str("stop")
                await ws.receive()
            writer.write.assert_called_once()
            writer.close.assert_called_once()
    asyncio.run(scenario())


@pytest.mark.parametrize("fault", ["unplug", "reconnect", "io"])
def test_board_failure_does_not_resume(tmp_path, monkeypatch, fault):
    ports = {k: tmp_path / k for k in ("port1", "port2")}
    for path in ports.values():
        path.touch()
    mobile = Mock()
    mobile.mobile_bus_ports.return_value = ports
    args = SimpleNamespace(dataset="test", episode=0, speed=1.)
    monkeypatch.setattr(motion, "load_episode", lambda *args: np.zeros((1003, 14)))
    execute = Mock(side_effect=OSError(5, "Input/output error"))
    monkeypatch.setattr(motion, "execute", execute)
    link = Mock()

    def wait(deadline):
        if fault != "io":
            ports["port1"].rename(tmp_path / "disconnected")
            if fault == "reconnect":
                ports["port1"].touch()

    link.wait.side_effect = wait
    with pytest.raises(RuntimeError, match="USB|I/O"):
        motion.run(mobile, args, Mock(), tmp_path, link)
    assert execute.call_count == int(fault == "io")


def test_powered_arm_blocks_playback_without_changing_torque():
    robot = Mock(is_calibrated=True)
    robot.left_arm_motors = [k[:-4] for k in motion.JOINTS[:6]]
    robot.right_arm_motors = [k[:-4] for k in motion.JOINTS[6:]]
    robot.base_motors = ["base_left_wheel", "base_right_wheel"]
    robot.bus1.read.side_effect = lambda field, *a, **kw: int(field == "Torque_Enable")
    robot.bus2.read.side_effect = lambda field, name, **kw: int(field == "Operating_Mode" and name.startswith("base"))
    with pytest.raises(RuntimeError, match="左臂 6/6"):
        motion.execute(robot, np.zeros((1, 14)), 1., Mock(), Mock())
    robot.send_action.assert_not_called()
    for bus in (robot.bus1, robot.bus2):
        bus.enable_torque.assert_not_called()
        bus.disable_torque.assert_not_called()
        bus.disconnect.assert_called_once_with(disable_torque=False)
