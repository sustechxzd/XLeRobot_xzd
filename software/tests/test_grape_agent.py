"""Exercise the decision graph offline. Tests never open serial ports or use API keys."""
import asyncio
from types import SimpleNamespace
from unittest.mock import Mock

from aiohttp.test_utils import TestClient, TestServer
import pytest

from software.recording_web import grape_agent as agent
from software.recording_web.server import Studio, create_app


@pytest.mark.parametrize("detections, calls, terminal", [
    ([True], ["detect_grapes", "finish"], "success"),
    ([False, True], ["detect_grapes", "move_viewpoint", "detect_grapes", "finish"], "success"),
    ([False, False], ["detect_grapes", "move_viewpoint", "detect_grapes", "request_human"], "handover"),
])
def test_graph(tmp_path, detections, calls, terminal):
    panel = Mock(folder=tmp_path)
    motion = Mock()
    skills = agent.System0(panel, Mock(), motion, Mock(), True)
    answers = iter(detections)

    def detect():
        found = next(answers)
        result = dict(found=found, score=.94 if found else None)
        skills.state["views"].append(result)
        return result

    skills.detect = detect
    choices = iter(calls)
    agent.run_graph(skills, lambda history: next(choices))
    assert [e["stage"] for e in skills.state["events"] if e["stage"] in agent.SKILLS] == calls
    assert skills.state["stage"] == terminal
    assert motion.run.call_count == len(detections) - 1
    if len(detections) == 2:
        args = motion.run.call_args.args[1]
        assert (args.dataset, args.episode, args.speed) == ("my_dataset_mobile_1798545905.9126866", 0, 1.0)


def test_no_motion_on_bad_decision_or_detection_error():
    skills = Mock()
    with pytest.raises(RuntimeError):
        agent.run_graph(skills, lambda _: "move_viewpoint")
    skills.detect.side_effect = RuntimeError("camera unavailable")
    with pytest.raises(RuntimeError):
        agent.run_graph(skills, lambda _: "detect_grapes")
    skills.move.assert_not_called()


def test_no_automatic_move_without_approval(tmp_path):
    link = Mock()
    link.wait.side_effect = InterruptedError()
    skills = agent.System0(Mock(folder=tmp_path), Mock(), Mock(), link, False)
    skills.state["views"].append({"found": False})
    with pytest.raises(InterruptedError):
        skills.move()
    skills.motion.run.assert_not_called()
    assert skills.state["stage"] == "approval"


def test_approval_is_scoped_to_current_socket(tmp_path):
    async def scenario():
        studio = Studio()
        writer = Mock()
        writer.is_closing.return_value = False
        writer.drain = lambda: asyncio.sleep(0)

        async def launch(mode, data):
            assert mode == "agent" and not data["automatic"]
            studio.process = SimpleNamespace(stdin=writer, returncode=None)
            studio.state.update(phase="agent", mode=mode)
            studio.folder = SimpleNamespace(name=str(tmp_path))
            studio.agent_state.update(stage="approval")

        studio.launch = launch
        headers = {"Host": "127.0.0.1:8765", "Origin": "http://127.0.0.1:8765"}
        async with TestClient(TestServer(create_app(8765, studio))) as client:
            async with client.ws_connect("/agent/run", headers=headers) as ws:
                await ws.send_json({"confirmed": True, "session": 0, "automatic": False})
                assert await ws.receive_str() == "ready"
                assert (await client.post("/command", headers=headers, json=dict(action="preview",session=0))).status == 409
                await ws.send_str("approve")
                await ws.send_str("stop")
                await ws.receive()
            assert (tmp_path / "approved").exists()
            writer.close.assert_called_once()

    asyncio.run(scenario())


def test_live_preview_reuses_camera_and_releases_before_launch(monkeypatch):
    from pathlib import Path
    from unittest.mock import AsyncMock

    async def scenario():
        studio = Studio()
        camera = Mock(returncode=None, wait=AsyncMock())
        spawn = AsyncMock(return_value=camera)
        monkeypatch.setattr(asyncio, "create_subprocess_exec", spawn)
        assert (await studio.live_frame(None)).status == 202
        first = studio.preview_timer
        folder = Path(studio.preview_dir.name)
        (folder / "head.jpg").write_bytes(b"image")
        assert (await studio.live_frame(None)).body == b"image"
        await studio.expire_preview(first)
        camera.terminate.assert_not_called()
        spawn.assert_awaited_once()
        # Stop at the point where the next worker would be created.
        spawn.side_effect = OSError("fake launch")
        with pytest.raises(OSError, match="fake launch"):
            await studio.launch("agent", {"automatic": False})
        studio.folder.cleanup()
        camera.terminate.assert_called_once()
        camera.wait.assert_awaited_once()
        assert not folder.exists()
        studio.process = Mock()
        assert (await studio.live_frame(None)).status == 409
        assert spawn.await_count == 2

    asyncio.run(scenario())


@pytest.mark.parametrize("positive", [True, False])
def test_sam_prompt_selection_preserves_threshold_and_mask(tmp_path, monkeypatch, positive):
    import torch
    from contextlib import nullcontext
    from PIL import Image
    from software.recording_web.grape_vision import GrapeVision

    monkeypatch.setattr(torch, "autocast", lambda *args, **kw: nullcontext())
    vision = GrapeVision.__new__(GrapeVision)
    vision.processor = Mock()

    def predict(state, prompt):
        scores = {"bunch of grapes": .3477, "grapes": .4316,
                  "cluster of grapes": .9219, "a bunch of dark purple grapes": .9453}
        mask = torch.zeros((1, 1, 8, 8), dtype=torch.bool)
        if prompt == "a bunch of dark purple grapes":
            mask[:, :, 2:5, 3:7] = True
        else:
            mask[:, :, 0, 0] = True
        score = scores[prompt]
        return {"scores": torch.tensor([score if positive else min(score, .49)]), "masks": mask}

    vision.processor.set_text_prompt.side_effect = predict
    path = tmp_path / "mask.png"
    result = vision.segment(Image.new("RGB", (8, 8)), path)
    assert result["found"] is positive
    assert path.exists() is positive
    vision.processor.set_image.assert_called_once()
    if positive:
        assert result["score"] == .9453
        assert result["box"] == [3, 2, 6, 4]
        assert result["pixels"] == 12
        assert Image.open(path).getpixel((0, 0)) == 0


@pytest.mark.parametrize("found", [True, False])
def test_failed_decision_can_only_finish_confirmed_detection(found):
    skills = Mock()
    skills.detect.return_value = {"found": found, "score": .95 if found else None}
    decide = Mock(side_effect=["detect_grapes", RuntimeError("timeout")])
    if found:
        agent.run_graph(skills, decide)
        assert skills.event.call_args.args[0] == "success"
    else:
        with pytest.raises(RuntimeError, match="timeout"):
            agent.run_graph(skills, decide)
    skills.move.assert_not_called()
