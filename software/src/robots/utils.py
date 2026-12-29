"""兼容 XLeRobot 相对导入的 LeRobot 机器人工具。"""

from lerobot.robots.utils import ensure_safe_goal_position, make_robot_from_config

__all__ = ["ensure_safe_goal_position", "make_robot_from_config"]
