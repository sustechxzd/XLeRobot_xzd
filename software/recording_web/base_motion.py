"""Agent-only playback. Construct a bus containing just the two drive wheels."""
from pathlib import Path
import time

if __package__:
    from .head_preview import moving_preview
    from .motion import Link, load_episode
else:
    from head_preview import moving_preview
    from motion import Link, load_episode

PORT = Path("/dev/serial/by-id/usb-1a86_USB_Single_Serial_5B8E113983-if00")
WHEELS = ["base_left_wheel", "base_right_wheel"]
ZERO = dict.fromkeys(WHEELS, 0)


def wheel_bus():
    from lerobot.motors import Motor, MotorNormMode
    from lerobot.motors.feetech import FeetechMotorsBus

    return FeetechMotorsBus(port=str(PORT), motors={
        name: Motor(i, "sts3215", MotorNormMode.RANGE_M100_100)
        for i, name in zip((9, 10), WHEELS, strict=True)
    })


def devices(camera):
    ids = []
    for path, name in ((PORT, "底盘控制板"), (camera, "头部相机")):
        try:
            stat = path.stat()
        except OSError as exc:
            raise RuntimeError(f"{name}连接不可用，请检查对应的 USB 接口") from exc
        ids.append((stat.st_rdev, stat.st_ino))
    return ids


def check_wheels(bus):
    for name in WHEELS:
        if bus.read("Operating_Mode", name, normalize=False, num_retry=1) != 1:
            raise RuntimeError(f"{name} 未配置为速度模式")
        if bus.read("Torque_Enable", name, normalize=False, num_retry=1):
            raise RuntimeError(f"{name} 已使能，请先检查底盘控制状态")


def stop_wheels(bus, panel):
    failures = []
    try:
        bus.port_handler.is_using = False
        bus.sync_write("Goal_Velocity", ZERO.copy(), num_retry=5)
        if bus.sync_read("Goal_Velocity", WHEELS, normalize=False, num_retry=1) != ZERO:
            failures.append("零速度目标未确认")
    except Exception:
        failures.append("停车指令未确认")
    for name in WHEELS:
        try:
            bus.port_handler.is_using = False
            bus.disable_torque([name], num_retry=2)
            if bus.read("Torque_Enable", name, normalize=False, num_retry=1):
                failures.append(f"{name} 仍使能")
        except Exception:
            failures.append(f"{name} 未确认解除使能")
    if failures:
        message = "，".join(failures) + "，请立即检查底盘"
        panel.update("stopping", error=message)
        raise RuntimeError(message)


def execute(bus, commands, panel, link, check_devices):
    enabling = False
    try:
        link.check()
        bus.connect()
        check_wheels(bus)
        check_devices()
        link.check()
        bus.sync_write("Goal_Velocity", ZERO.copy())
        if bus.sync_read("Goal_Velocity", WHEELS, normalize=False, num_retry=1) != ZERO:
            raise RuntimeError("底盘未确认零速度目标，取消使能")
        link.check()
        enabling = True
        bus.enable_torque(WHEELS)
        start = time.monotonic()
        for index, command in enumerate(commands):
            deadline = start + index / 30
            link.wait(deadline)
            check_devices()
            bus.sync_read("Present_Velocity", WHEELS, normalize=False, num_retry=1)
            link.check()
            if time.monotonic() - deadline > .1:
                raise RuntimeError("底盘控制循环超时")
            bus.sync_write("Goal_Velocity", command)
            panel.update("moving", frames=index + 1)
        link.wait(start + len(commands) / 30)
    finally:
        try:
            if enabling:
                stop_wheels(bus, panel)
        finally:
            if bus.is_connected:
                bus.disconnect(disable_torque=False)


def run(mobile, args, panel, root, link):
    from robots.xlerobot_2wheels.config_xlerobot_2wheels import HEAD_CAMERA_PATH

    link.check()
    rows = load_episode(root / "XLeVR", args.dataset, args.episode, wheels_only=True)
    if args.speed != 1.0:
        raise ValueError("底盘技能只允许原速回放")
    config = mobile.XLerobot2WheelsConfig(cameras={})
    commands = [mobile.XLerobot2Wheels.wheel_commands(x, theta, config.wheel_radius, config.wheelbase)
                for x, theta in rows]
    initial = devices(HEAD_CAMERA_PATH)

    with moving_preview(args.preview_folder, link) as check_preview:
        def check_devices():
            check_preview()
            if devices(HEAD_CAMERA_PATH) != initial:
                raise RuntimeError("头部相机或底盘控制板发生重连，取消移动")

        for seconds in (3, 2, 1):
            panel.update("countdown", seconds=seconds, frames=0, limit=len(rows), fps=30)
            link.wait(time.monotonic() + 1)
            check_devices()
        execute(wheel_bus(), commands, panel, link, check_devices)
    panel.update("stopping", frames=len(rows), finished=True)
