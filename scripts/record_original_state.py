#!/usr/bin/env python3
"""记录 XLeRobot 双臂和头部电机的当前角度。"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys


# 项目根目录取自运行脚本时的当前工作目录（等价于 shell 中的 pwd）。
PROJECT_ROOT = Path.cwd()
SOFTWARE_SRC = PROJECT_ROOT / "software" / "src"
if str(SOFTWARE_SRC) not in sys.path:
    sys.path.insert(0, str(SOFTWARE_SRC))

def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="保存 XLeRobot 当前双臂和头部姿态")
    parser.add_argument("--name", default="arms_and_head")
    parser.add_argument("--robot-id", default="my_xlerobot_2wheels_lab")
    parser.add_argument("--port1", default="/dev/ttyACM0")
    parser.add_argument("--port2", default="/dev/ttyACM1")
    args = parser.parse_args(argv)

    # 延迟导入硬件依赖，使 --help 和静态测试不需要连接机器人环境。
    from robots.xlerobot_2wheels import XLerobot2Wheels, XLerobot2WheelsConfig
    from robots.xlerobot_2wheels.original_state import save_original_state

    robot = None
    try:
        config = XLerobot2WheelsConfig(
            id=args.robot_id,
            port1=args.port1,
            port2=args.port2,
            include_head_motor_features=True,
        )
        robot = XLerobot2Wheels(config)
        robot.connect()
        path = save_original_state(robot, args.name)
        print(f"已保存初始姿态: {path}")
        return 0
    finally:
        if robot is not None:
            try:
                robot.disconnect()
            except Exception as exc:
                print(f"警告：机器人断开失败: {exc}", file=sys.stderr)


if __name__ == "__main__":
    raise SystemExit(main())
