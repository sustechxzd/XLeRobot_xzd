"""读取、保存并恢复 XLeRobot 的固定初始姿态。

姿态文件只保存电机角度，不保存相机、底盘速度或 VR 状态。录制程序可以
通过 ``XLEROBOT_ORIGINAL_STATE`` 指定文件；未指定时自动选择
``config/original_state`` 下修改时间最新的 JSON 文件。
"""

from __future__ import annotations

from datetime import datetime, timezone
import json
import os
from pathlib import Path
import re
import time
from typing import Any, Mapping


PROJECT_ROOT = Path(__file__).resolve().parents[4]
ORIGINAL_STATE_DIR = PROJECT_ROOT / "config" / "original_state"
ARM_JOINT_NAMES = (
    "left_arm_shoulder_pan",
    "left_arm_shoulder_lift",
    "left_arm_elbow_flex",
    "left_arm_wrist_flex",
    "left_arm_wrist_roll",
    "left_arm_gripper",
    "right_arm_shoulder_pan",
    "right_arm_shoulder_lift",
    "right_arm_elbow_flex",
    "right_arm_wrist_flex",
    "right_arm_wrist_roll",
    "right_arm_gripper",
)
HEAD_JOINT_NAMES = ("head_motor_1", "head_motor_2")
ALL_JOINT_NAMES = ARM_JOINT_NAMES + HEAD_JOINT_NAMES
MOTOR_READ_RETRIES = 2


def _safe_name(name: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9_.-]+", "_", name.strip())
    cleaned = cleaned.strip("._")
    if not cleaned:
        raise ValueError("姿态文件名称不能为空")
    return cleaned


def save_original_state(robot: Any, name: str, output_dir: Path | None = None) -> Path:
    """从已连接的机器人读取 14 个电机角度并保存为 JSON。"""
    output_dir = Path(output_dir) if output_dir is not None else ORIGINAL_STATE_DIR
    output_dir.mkdir(parents=True, exist_ok=True)

    left = robot.bus1.sync_read(
        "Present_Position", robot.left_arm_motors, num_retry=MOTOR_READ_RETRIES
    )
    right = robot.bus2.sync_read(
        "Present_Position", robot.right_arm_motors, num_retry=MOTOR_READ_RETRIES
    )
    head = robot.bus1.sync_read(
        "Present_Position", robot.head_motors, num_retry=MOTOR_READ_RETRIES
    )
    positions = {**left, **right, **head}
    missing = [motor for motor in ALL_JOINT_NAMES if motor not in positions]
    if missing:
        raise RuntimeError(f"机器人反馈缺少姿态字段: {', '.join(missing)}")

    timestamp = datetime.now(timezone.utc)
    filename = f"{_safe_name(name)}_{timestamp.astimezone().strftime('%Y%m%d_%H%M%S')}.json"
    path = output_dir / filename
    payload = {
        "schema_version": 1,
        "created_at": timestamp.isoformat(),
        "robot_type": "xlerobot_2wheels",
        "units": "degrees",
        "joint_order": list(ALL_JOINT_NAMES),
        "positions": {motor: float(positions[motor]) for motor in ALL_JOINT_NAMES},
    }
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return path


def resolve_original_state_path(path: str | Path | None = None) -> Path:
    """解析姿态文件：显式参数 > 环境变量 > 日期最新文件。"""
    candidate = path or os.getenv("XLEROBOT_ORIGINAL_STATE")
    if candidate:
        resolved = Path(candidate).expanduser()
        if not resolved.is_absolute():
            resolved = PROJECT_ROOT / resolved
        if not resolved.is_file():
            raise FileNotFoundError(f"找不到初始姿态文件: {resolved}")
        return resolved

    candidates = list(ORIGINAL_STATE_DIR.glob("*.json"))
    if not candidates:
        raise FileNotFoundError(
            f"{ORIGINAL_STATE_DIR} 下没有 JSON 姿态文件，请先运行 record_original_state.py"
        )
    return max(candidates, key=lambda candidate: candidate.stat().st_mtime)


def load_original_state(path: str | Path | None = None) -> tuple[Path, dict[str, float]]:
    """加载并校验姿态 JSON，返回文件路径和电机角度映射。"""
    resolved = resolve_original_state_path(path)
    try:
        payload = json.loads(resolved.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError(f"初始姿态文件不是有效 JSON: {resolved}") from exc
    positions = payload.get("positions") if isinstance(payload, Mapping) else None
    if not isinstance(positions, Mapping):
        raise ValueError(f"初始姿态文件缺少 positions 对象: {resolved}")
    missing = [motor for motor in ALL_JOINT_NAMES if motor not in positions]
    if missing:
        raise ValueError(f"初始姿态文件缺少字段: {', '.join(missing)}")
    try:
        values = {motor: float(positions[motor]) for motor in ALL_JOINT_NAMES}
    except (TypeError, ValueError) as exc:
        raise ValueError(f"初始姿态文件包含非数字角度: {resolved}") from exc
    return resolved, values


def move_robot_to_original_state(
    robot: Any,
    positions: Mapping[str, float],
    duration_s: float = 2.0,
    fps: float = 30.0,
) -> None:
    """将双臂和头部平滑移动到 JSON 中的固定姿态。"""
    motor_groups = (
        (robot.bus1, tuple(robot.left_arm_motors) + tuple(robot.head_motors)),
        (robot.bus2, tuple(robot.right_arm_motors)),
    )
    current: dict[str, float] = {}
    for bus, motors in motor_groups:
        feedback = bus.sync_read("Present_Position", motors, num_retry=MOTOR_READ_RETRIES)
        current.update({motor: float(value) for motor, value in feedback.items()})
    missing = [motor for motor in ALL_JOINT_NAMES if motor not in current]
    if missing:
        raise RuntimeError(f"机器人当前反馈缺少姿态字段: {', '.join(missing)}")

    steps = max(1, int(round(max(duration_s, 0.0) * fps)))
    period = max(duration_s, 0.0) / steps
    print(f"[POSE] Moving arms and head to fixed pose ({steps} steps)...")
    for step in range(1, steps + 1):
        ratio = step / steps
        smooth = ratio * ratio * (3.0 - 2.0 * ratio)
        action = {
            f"{motor}.pos": current[motor] + (float(positions[motor]) - current[motor]) * smooth
            for motor in ALL_JOINT_NAMES
        }
        robot.send_action(action)
        if period > 0:
            time.sleep(period)

    # 这里只负责发送复位轨迹，不再读取反馈或判断误差；到位情况由操作者自行确认。
    print("[POSE] Fixed pose command sent; starting recording.")
