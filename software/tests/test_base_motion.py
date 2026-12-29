"""Exercise isolated wheel playback using simulated motor I/O and time."""
from types import SimpleNamespace
from unittest.mock import Mock, call

import pytest

from software.recording_web import base_motion as base


def fake_bus():
    bus = Mock(is_connected=True)
    bus.read.side_effect = lambda field, *a, **kw: int(field == "Operating_Mode")
    bus.sync_read.return_value = base.ZERO.copy()
    return bus


@pytest.mark.parametrize("fault", [None, "camera", "heartbeat", "partial_enable", "stop"])
def test_wheel_targets_and_cleanup(monkeypatch, fault):
    now = [0.]
    monkeypatch.setattr(base, "time", SimpleNamespace(monotonic=lambda: now[0]))
    link, panel, check = Mock(), Mock(), Mock()
    link.wait.side_effect = lambda deadline: now.__setitem__(0, deadline)
    bus = fake_bus()
    commands = [dict(zip(base.WHEELS, (-853, 853)))] * 1003
    if fault == "camera":
        check.side_effect = [None] * 384 + [RuntimeError("camera")]
    if fault == "heartbeat":
        link.wait.side_effect = InterruptedError()
    if fault == "partial_enable":
        bus.enable_torque.side_effect = RuntimeError("enable")
    if fault == "stop":
        bus.disable_torque.side_effect = [RuntimeError("left"), None]
    if fault:
        with pytest.raises((RuntimeError, InterruptedError)):
            base.execute(bus, commands, panel, link, check)
        if fault == "camera":
            assert panel.update.call_args == call("moving", frames=383)
        if fault == "stop":
            assert "未确认" in panel.update.call_args.kwargs["error"]
    else:
        base.execute(bus, commands, panel, link, check)
        assert now[0] == pytest.approx(1003 / 30)
        assert bus.sync_write.call_count == 1005
        assert panel.update.call_args == call("moving", frames=1003)
    bus.enable_torque.assert_called_once_with(base.WHEELS)
    assert bus.sync_write.call_args.args == ("Goal_Velocity", base.ZERO)
    for command in bus.sync_write.call_args_list:
        assert command.args[0] == "Goal_Velocity"
        assert set(command.args[1]) == {"base_left_wheel", "base_right_wheel"}
    assert bus.disable_torque.call_args_list == [call([name], num_retry=2) for name in base.WHEELS]
    bus.disconnect.assert_called_once_with(disable_torque=False)


def test_wheels_already_enabled():
    bus = fake_bus()
    bus.read.side_effect = None
    bus.read.return_value = 1
    with pytest.raises(RuntimeError, match="已使能"):
        base.execute(bus, [], Mock(), Mock(), Mock())
    bus.enable_torque.assert_not_called()
    bus.sync_write.assert_not_called()
    bus.disable_torque.assert_not_called()
    bus.disconnect.assert_called_once_with(disable_torque=False)


def test_preview_released_before_second_capture(monkeypatch, tmp_path):
    from software.recording_web import head_preview
    import threading

    released = threading.Event()
    clock = SimpleNamespace(monotonic=lambda: 10.)
    monkeypatch.setattr(head_preview, "time", clock)

    def reader(folder, stop, publish):
        assert folder == tmp_path
        publish(10.)
        stop.wait(2)
        released.set()

    monkeypatch.setattr(head_preview, "preview", reader)
    with head_preview.moving_preview(tmp_path, Mock()) as check:
        check()
        clock.monotonic = lambda: 11.1
        with pytest.raises(RuntimeError, match="画面未更新"):
            check()
    assert released.is_set()


def test_preview_failure_before_countdown(monkeypatch, tmp_path):
    from software.recording_web import head_preview

    monkeypatch.setattr(head_preview, "preview", Mock(side_effect=OSError("camera")))
    with pytest.raises(RuntimeError, match="预览失败"):
        with head_preview.moving_preview(tmp_path, Mock()):
            pytest.fail("cannot start without a camera")
