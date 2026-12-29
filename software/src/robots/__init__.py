"""XLeRobot 本地机器人包。

通用机器人接口继续复用 LeRobot；具体的 XLeRobot 配置和实现从本仓库加载。
"""

from lerobot.robots.config import RobotConfig
from lerobot.robots.robot import Robot
from lerobot.robots.utils import ensure_safe_goal_position, make_robot_from_config

__all__ = [
    "RobotConfig",
    "Robot",
    "ensure_safe_goal_position",
    "make_robot_from_config",
]
