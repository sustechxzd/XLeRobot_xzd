"""Execute one validated local mobile episode. No motion from browser-supplied vectors."""
import json
import os
import sys
import time

import numpy as np
import pyarrow.parquet as pq

if __package__:
    from . import replay
else:
    import replay

JOINTS = [f"{side}_arm_{joint}.pos" for side in ("left", "right")
          for joint in ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper")]
NAMES = JOINTS + ["x.vel", "theta.vel"]
ARM = [i for i in range(12) if i not in (5, 11)]
SPEEDS = (0.5, 1.0)
HEARTBEAT_TIMEOUT = 0.6


def load_episode(root, dataset, number, *, wheels_only=False):
    library, files = replay.scan(root)
    ds = next((item for item in library if item["name"] == dataset), None)
    if not ds or ds["fps"] != 30:
        raise ValueError("需要本机 30 FPS 的移动录制数据集")
    ep = next((e for e in ds["episodes"] if e["index"] == number), None)
    if not ep or not 1 <= ep["frames"] <= 1800:
        raise ValueError("未找到指定回合或帧数异常")
    meta = json.loads(replay.local_file(root, root / dataset / "meta/info.json").read_text())
    if meta["features"]["action"]["names"] != NAMES:
        raise ValueError("动作字段和本机双臂底盘配置不一致")
    table = pq.read_table(files[f"{dataset}/{number}/actions"], columns=["frame_index", "action"],
                          filters=[("episode_index", "=", number)]).sort_by("frame_index")
    if table["frame_index"].to_pylist() != list(range(ep["frames"])):
        raise ValueError("回合帧缺失或重复")
    rows = np.asarray(table["action"].to_pylist(), dtype=float)
    if rows.shape != (ep["frames"], 14) or not np.isfinite(rows[:, 12:] if wheels_only else rows).all():
        raise ValueError("动作数据无效")
    if (np.any(abs(rows[:, 12]) > .30001) or np.any(abs(rows[:, 13]) > 90)
            or np.any(rows[:, 12] * rows[:, 13] != 0)):
        raise ValueError("底盘指令超出录制器范围")
    if wheels_only:
        return rows[:, 12:].copy()
    # Match the normalized limits enforced by LeRobot's motor driver.
    if np.any(abs(rows[:, :12]) > 110) or np.any(rows[:, [5, 11]] < 0):
        raise ValueError("关节指令超出范围")
    rows[:, :12] = np.clip(rows[:, :12], -100, 100)
    if (np.any(abs(np.diff(rows[:, ARM], axis=0)) > 12)
            or np.any(abs(np.diff(rows[:, [5, 11]], axis=0)) > 46)):
        raise ValueError("相邻帧关节目标跳变过大，取消实机回放")
    return rows


class Link:
    """Only fresh pulses from the controlling tab keep the motion worker alive."""
    def __init__(self, fd):
        self.fd = fd
        os.set_blocking(fd, False)
        self.last = 0.0

    def check(self):
        try:
            while True:
                chunk = os.read(self.fd, 65536)
                if not chunk:
                    raise InterruptedError("回放已停止或控制页面已断开")
                self.last = float(chunk.splitlines()[-1])
        except BlockingIOError:
            pass
        if time.monotonic() - self.last > HEARTBEAT_TIMEOUT:
            raise InterruptedError("控制页面心跳超时，已取消回放")

    def wait(self, deadline):
        while True:
            self.check()
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                return
            time.sleep(min(0.015, remaining))


def positions(robot, register="Present_Position"):
    values = {}
    for bus, motors in [(robot.bus1, robot.left_arm_motors), (robot.bus2, robot.right_arm_motors)]:
        values.update(bus.sync_read(register, motors, num_retry=1))
    current = np.array([values[k.removesuffix(".pos")] for k in JOINTS], dtype=float)
    if not np.isfinite(current).all():
        raise RuntimeError("关节反馈无效")
    return current


def preflight(robot, first):
    # No torque, calibration or mode changes during validation.
    if not robot.is_calibrated:
        raise RuntimeError("舵机校准与本地校准不一致，请先检查校准")
    powered = []
    for bus, motors, mode in [(robot.bus1, robot.left_arm_motors, 0),
                              (robot.bus2, robot.right_arm_motors, 0),
                              (robot.bus2, robot.base_motors, 1)]:
        for motor in motors:
            if bus.read("Operating_Mode", motor, normalize=False) != mode:
                raise RuntimeError(f"{motor} 控制模式不匹配，请先检查机器人配置")
            if bus.read("Torque_Enable", motor, normalize=False):
                powered.append(motor)
    if powered:
        groups = []
        for name, motors in (("左臂", robot.left_arm_motors), ("右臂", robot.right_arm_motors),
                             ("底盘", robot.base_motors)):
            count = sum(m in powered for m in motors)
            if count:
                groups.append(f"{name} {count}/{len(motors)}")
        raise RuntimeError("、".join(groups) + " 个电机仍处于使能状态。请检查是否有其他控制会话或断线后未解除的扭矩。")
    current = positions(robot)
    delta = abs(current - first[:12])
    if delta.max() > 20:
        raise RuntimeError(f"{JOINTS[delta.argmax()]} 与首帧偏差过大，请先将机器人调整到录制起姿")
    return current


def execute(robot, rows, speed, panel, link):
    if speed not in SPEEDS:
        raise ValueError("回放速度无效")
    enabled = []
    try:
        link.check()
        robot.bus1.connect()
        robot.bus2.connect()
        current = preflight(robot, rows[0])
        link.check()
        panel.update("aligning")
        # Prime targets before enabling torque so old servo targets cannot be replayed.
        robot.stop_base()
        robot.send_action(dict(zip(JOINTS, current.tolist())))
        wheels = robot.bus2.sync_read("Goal_Velocity", robot.base_motors, normalize=False, num_retry=1)
        if any(wheels[name] != 0 for name in robot.base_motors):
            raise RuntimeError("未确认底盘零速度目标，取消使能")
        if abs(positions(robot, "Goal_Position") - current).max() > 1:
            raise RuntimeError("关节目标读回不一致，取消使能")
        for bus, motors in [(robot.bus1, robot.left_arm_motors), (robot.bus2, robot.right_arm_motors),
                            (robot.bus2, robot.base_motors)]:
            link.check()
            enabled.append((bus, motors))
            bus.enable_torque(motors)
        for i in range(1, 61):
            link.wait(time.monotonic() + 1/30)
            target = current + (rows[0, :12] - current) * (i / 60)
            robot.send_action(dict(zip(JOINTS, target.tolist())))
        if abs(positions(robot)[ARM] - rows[0, ARM]).max() > 6:
            raise RuntimeError("双臂未到达录制起姿，取消回放")
        start = time.monotonic()
        period = 1 / (30 * speed)
        for index, row in enumerate(rows):
            deadline = start + index * period
            link.wait(deadline)
            actual = positions(robot)
            robot.bus2.sync_read("Present_Velocity", robot.base_motors, num_retry=1)
            if abs(actual[ARM] - row[ARM]).max() > 20:
                raise RuntimeError("机械臂跟随偏差过大，已中止")
            link.check()
            if time.monotonic() - deadline > 0.1:
                raise RuntimeError("回放控制循环超时，已中止")
            action = dict(zip(NAMES, row.tolist()))
            # Stretch frame time and scale both base velocities to preserve commanded travel.
            action["x.vel"] *= speed
            action["theta.vel"] *= speed
            robot.send_action(action)
            panel.update("moving", frames=index + 1)
        link.wait(start + len(rows) * period)
    finally:
        # Always attempt a zero wheel command first, even after a failed serial transaction.
        try:
            if enabled:
                robot.bus2.port_handler.is_using = False
                robot.stop_base()
        finally:
            for bus, motors in reversed(enabled):
                bus.port_handler.is_using = False
                for name in motors:
                    try:
                        bus.disable_torque([name], num_retry=2)
                    except Exception as exc:
                        print(f"无法解除 {name} 扭矩：{exc}", flush=True)
                        panel.update("stopping", error="部分电机未确认解除扭矩，请检查硬件")
            for bus in (robot.bus2, robot.bus1):
                if bus.is_connected:
                    bus.disconnect(disable_torque=False)


def board_ids(ports):
    ids = {}
    for key, name in (("port1", "左臂"), ("port2", "右臂及底盘")):
        try:
            device = os.stat(ports[key])
        except OSError as exc:
            raise RuntimeError(f"{name}控制板不可用，请检查 USB 集线器和连接线") from exc
        ids[name] = (device.st_rdev, device.st_ino, device.st_ctime_ns)
    return ids


def run(mobile, args, panel, root, link=None):
    if link is None:
        link = Link(sys.stdin.fileno())
    link.check()
    rows = load_episode(root / "XLeVR", args.dataset, args.episode)
    ports = mobile.mobile_bus_ports()
    if not ports:
        raise RuntimeError("未识别本机双臂控制板序列号")
    config = mobile.XLerobot2WheelsConfig(id="my_xlerobot_2wheels_lab", cameras={},
                                         include_head_motor_features=False, **ports)
    robot = mobile.XLerobot2Wheels(config)
    boards = board_ids(ports)
    for seconds in (3, 2, 1):
        panel.update("countdown", seconds=seconds, frames=0, limit=len(rows), fps=30)
        link.wait(time.monotonic() + 1)
        if board_ids(ports) != boards:
            raise RuntimeError("倒计时期间 USB 控制板发生变化，已取消实机回放")
    try:
        execute(robot, rows, args.speed, panel, link)
    except InterruptedError:
        raise
    except Exception as exc:
        current = board_ids(ports)
        changed = [name for name in boards if current[name] != boards[name]]
        if changed:
            raise RuntimeError("、".join(changed) + "控制板断线重连，实机回放已中止") from exc
        if getattr(exc, "errno", None) == 5 or "Input/output error" in str(exc):
            raise RuntimeError("实机通信 I/O 错误，请检查 USB 集线器、连接线和供电") from exc
        raise
    panel.update("stopping", frames=len(rows), finished=True)
