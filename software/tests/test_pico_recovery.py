import asyncio
import json
import runpy
import time
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

from XLeVR.xlevr.inputs.vr_ws_server import VRWebSocketServer

script = Path(__file__).parents[1] / "examples/8_vr_teleop_with_dataset_recording_mobile.py"
MobileTracking = runpy.run_path(str(script))["MobileTracking"]


def packet(x=0, grip=False):
    hand = {"position": {"x": x, "y": 0, "z": 0}, "gripActive": grip,
            "thumbstick": {"x": x, "y": 0}, "buttons": {}}
    return {"leftController": hand, "rightController": hand}


def test_pause_and_rearm():
    server = VRWebSocketServer(asyncio.Queue(), SimpleNamespace(vr_to_robot_scale=1))
    robot, left, right = Mock(), Mock(), Mock()
    tracking = MobileTracking(robot, left, right)

    def read(**kw):
        asyncio.run(server.process_controller_data(packet(**kw)))
        return tracking.read(server.latest_pair)

    assert tracking.read(None) is None
    assert read(grip=True) is None
    assert read() is not None
    assert read(x=1)["right"].metadata["thumbstick"]["x"] == 1
    stale = (time.monotonic() - 1, *server.latest_pair[1:])
    assert tracking.read(stale) is None
    assert tracking.read(stale) is None
    assert read(x=1) is None
    assert read(grip=True) is None
    assert read() is not None
    assert robot.stop_base.call_count == 2
    assert left.reset_tracking_reference.call_count == right.reset_tracking_reference.call_count == 2
    server.stream_id += 1
    assert read(grip=True) is None
    assert read() is not None
    assert robot.stop_base.call_count == 3


def test_old_socket_cannot_override_or_clear_new_pair():
    class Socket:
        remote_address = "test"

        def __init__(self):
            self.messages = asyncio.Queue()

        async def __aiter__(self):
            while (value := await self.messages.get()) is not None:
                yield json.dumps(packet(x=value))

    async def scenario():
        server = VRWebSocketServer(asyncio.Queue(), SimpleNamespace(vr_to_robot_scale=1))
        old, new = Socket(), Socket()
        first = asyncio.create_task(server.websocket_handler(old))
        await old.messages.put(1)
        await asyncio.sleep(0)
        assert server.latest_pair[1] == 1
        second = asyncio.create_task(server.websocket_handler(new))
        await new.messages.put(0)
        await asyncio.sleep(0)
        await old.messages.put(1)
        await old.messages.put(None)
        await first
        assert server.latest_pair[1] == 2
        assert server.latest_pair[3].metadata["thumbstick"]["x"] == 0
        await new.messages.put(None)
        await second
        assert server.latest_pair is None

    asyncio.run(scenario())
