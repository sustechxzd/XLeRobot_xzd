#!/usr/bin/env python3
"""
XLerobot 双臂两轮机器人 VR 遥操与 LeRobot 数据集采集程序。

主要流程：
1. 连接机器人、左右机械臂、头部电机和摄像头。
2. 通过 XLeVR 接收左右手柄位姿和摇杆数据。
3. 使用相邻两帧 VR 位姿差值进行增量式（delta）控制。
4. 以 FPS 指定的频率同步记录关节状态、控制指令和三路图像。
5. 后台线程按 episode 保存 LeRobot v3.0 数据并上传 Hugging Face Hub。
"""

# Python 标准库
import argparse
import asyncio
import logging
import math
import os
from pathlib import Path
import sys
import threading
import time
import traceback
import queue

# 第三方库
import numpy as np

# 直接通过文件路径运行时，Python 默认只会将 software/examples 加入 sys.path。
# 同时加入 XLeRobot 的 software/src，确保机器人配置来自本仓库。
PROJECT_ROOT = Path(__file__).resolve().parents[2]
SOFTWARE_SRC = PROJECT_ROOT / "software" / "src"
for import_root in (SOFTWARE_SRC, PROJECT_ROOT):
    if str(import_root) not in sys.path:
        sys.path.insert(0, str(import_root))

from XLeVR.vr_monitor import VRMonitor
from robots.xlerobot_2wheels import XLerobot2Wheels, XLerobot2WheelsConfig
from robots.xlerobot_2wheels.config_xlerobot_2wheels import xlerobot_2wheels_cameras_config
from robots.xlerobot_2wheels.original_state import (
    load_original_state,
    move_robot_to_original_state,
)
from lerobot.configs import RGBEncoderConfig
from lerobot.utils.robot_utils import precise_sleep
from lerobot.model.SO101Robot import SO101Kinematics
from lerobot.datasets.lerobot_dataset import LeRobotDataset
from lerobot.utils.constants import ACTION, OBS_STR
from lerobot.utils.feature_utils import build_dataset_frame, hw_to_dataset_features
from lerobot.utils.visualization_utils import init_rerun, log_rerun_data, shutdown_rerun

# 日志配置
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

# 关节映射配置：将逻辑关节名映射到机器人硬件电机名，键是逻辑关节名，值是机器人硬件电机名
LEFT_JOINT_MAP = {
    "shoulder_pan": "left_arm_shoulder_pan",
    "shoulder_lift": "left_arm_shoulder_lift",
    "elbow_flex": "left_arm_elbow_flex",
    "wrist_flex": "left_arm_wrist_flex",
    "wrist_roll": "left_arm_wrist_roll",
    "gripper": "left_arm_gripper",
}

RIGHT_JOINT_MAP = {
    "shoulder_pan": "right_arm_shoulder_pan",
    "shoulder_lift": "right_arm_shoulder_lift",
    "elbow_flex": "right_arm_elbow_flex",
    "wrist_flex": "right_arm_wrist_flex",
    "wrist_roll": "right_arm_wrist_roll",
    "gripper": "right_arm_gripper",
}

HEAD_MOTOR_MAP = {
    "head_motor_1": "head_motor_1",
    "head_motor_2": "head_motor_2",
}

# 关节校准系数 —— 需手动编辑
# 格式：[关节名称, 零位偏移量(度), 缩放系数]
# 注意：当前控制流程尚未读取该表，修改它不会改变机械臂动作。
JOINT_CALIBRATION = [
    ['shoulder_pan', 6.0, 1.0],       # 关节 1：肩部水平旋转
    ['shoulder_lift', 2.0, 0.97],     # 关节 2：肩部抬升
    ['elbow_flex', 0.0, 1.05],        # 关节 3：肘部屈伸
    ['wrist_flex', 0.0, 0.54],        # 关节 4：手腕俯仰
    ['wrist_roll', 0.0, 0.2],         # 关节 5：手腕滚转
    ['gripper', 0.0, 1.0],            # 关节 6：夹爪
]

# 遥操功能开关
ENABLE_LEFT_HAND = True
ENABLE_HEAD = False  # 若设置为 False，不再控制头部电机，数据维度从双臂加头部的 14 维变成双臂 12 维。。

# 机械臂控制参数：增大增益会提高灵敏度，减小则会更慢、更平滑。
ARM_VR_X_GAIN = 220.0             # VR X 方向位移差的预放大倍数
ARM_VR_Y_GAIN = 70.0              # VR Y 方向位移差的预放大倍数
ARM_VR_Z_GAIN = 70.0              # VR Z 方向位移差的预放大倍数
ARM_POSITION_SCALE = 0.01         # 末端位置总体灵敏度
ARM_ANGLE_SCALE = 1.0             # 手腕俯仰和滚转灵敏度
ARM_SHOULDER_PAN_SCALE = 200.0    # 肩部水平旋转灵敏度
ARM_POSITION_DELTA_LIMIT = 0.01   # 每个控制周期允许的最大位置增量
ARM_ANGLE_DELTA_LIMIT = 8.0       # 每个控制周期允许的最大角度增量
ARM_IK_SMOOTHING = 0.1            # IK 结果平滑系数：越小越平滑，但响应越慢
ARM_CONTROL_KP = 1.0              # 关节位置 P 控制增益
ARM_RESET_DURATION_S = 2.0        # 每个 episode 后双臂回到启动姿态所需时间

# 头部控制参数：所有目标位置都相对于程序启动时测得的头部姿态。
HEAD_YAW_INITIAL_OFFSET = 0.0      # 水平电机初始偏置
HEAD_PITCH_INITIAL_OFFSET = 0.0    # 俯仰电机初始偏置
HEAD_YAW_RANGE = 45.0              # 相对初始位置的左右最大范围
HEAD_PITCH_RANGE = 30.0            # 相对初始位置的上下最大范围
HEAD_ABSOLUTE_LIMIT = 90.0         # 头部电机的绝对安全限位
HEAD_JOYSTICK_DEADZONE = 0.15      # 左摇杆死区，用于过滤中心漂移
HEAD_MAX_SPEED = 25.0              # 头部目标位置的最大变化速率
HEAD_YAW_DIRECTION = 1.0           # 水平方向系数；改为 -1 可反转方向
HEAD_PITCH_DIRECTION = -1.0        # VR 摇杆向上时 Y 值为负，因此这里取反

# 该 VR 手柄上报的右摇杆 X/Y 轴与物理方向对调：
# 物理前后方向由 X 轴上报，物理左右方向由 Y 轴上报。
BASE_JOYSTICK_DEADZONE = 0.2       # 底盘摇杆死区
# 前后轴与左右轴的最小幅值差；差值不足时视为方向边界死区，不输出动作。
BASE_DIRECTION_SEPARATION = 0.15
BASE_FORWARD_DIRECTION = -1.0      # 前后方向系数
BASE_TURN_DIRECTION = 1.0          # 左右转向系数

# 数据采集配置
EPISODE_LEN = 1800                  # 每个 episode 的帧数；时间为 EPISODE_LEN / 30 FPS
RESET_LEN = 150                    # 预留的复位帧数，当前主循环未使用
NR_OF_EPISODES = 110               # 计划采集的 episode 总数
TASK = "Pick up the red drink from the table in front of you and place it on the table to your right."              # 写入每帧数据的任务文本

# 相机读取容错参数。三路 USB 相机偶尔会因总线调度抖动错过一帧，不能因此
# 直接终止整个 episode；但持续没有新图像时必须停止录制，避免保存冻结画面。
CAMERA_ASYNC_TIMEOUT_MS = 300
CAMERA_RECENT_FRAME_MAX_AGE_MS = 750
CAMERA_STALL_ABORT_S = 3.0
CAMERA_WARNING_INTERVAL_S = 1.0

# Dynamixel/Feetech 总线偶发丢包时，不应因为一次 sync-read 失败就结束录制。
# LeRobot 的 sync_read(num_retry=2) 表示首次读取失败后再重试 2 次，共 3 次尝试。
MOTOR_READ_RETRIES = 2
MOTOR_READ_MAX_CONSECUTIVE_FAILURES = 30  # 约 1 秒（30 FPS）仍失败才终止，避免静默失控。

# 使用线程写图，避免 Ctrl+C 同时中断 multiprocessing 子进程后造成 queue.join() 死锁。
# 三路 640×480 图像使用 12 个线程即可，不需要原来的 10 进程 × 5 线程。
IMAGE_WRITER_PROCESSES = 0
IMAGE_WRITER_THREADS = 12
DATASET_SHUTDOWN_TIMEOUT_S = 15.0

DATASET_REPO = "dongdong123123/XLeRobot_arms_5"  # Hugging Face 数据集仓库 ID
FPS = 30                                         # 控制循环与数据集帧率

# Rerun 只显示实际写入数据集的 observation，不显示 action 或 VR 手柄数据。
ENABLE_OBSERVATION_RERUN = False  # True 时会在 Rerun 中显示 observation，False 时不显示。
RERUN_COMPRESS_IMAGES = True  # 仅压缩 Rerun 显示流，不改变数据集中的原始图像。
RERUN_LOG_EVERY_N_FRAMES = 2  # Rerun 约 15 FPS，数据集仍按 30 FPS 完整录制。
RERUN_SERVER_IP = os.getenv("XLEROBOT_RERUN_IP")
RERUN_SERVER_PORT = int(os.getenv("XLEROBOT_RERUN_PORT", "0")) or None

# 高频日志默认关闭；需要确认逐帧写入状态时可临时改为 True。
PRINT_EVERY_DATASET_FRAME = False


def sync_read_with_retry(bus, data_name, motors):
    """读取电机反馈，并在一次通信丢包时自动重试。

    ``num_retry`` 由底层总线实现，避免在应用层重复创建同步读取器；
    调用方仍需处理连续重试失败的 ``ConnectionError``。
    """
    return bus.sync_read(data_name, motors, num_retry=MOTOR_READ_RETRIES)


def make_rgb_encoder_config() -> RGBEncoderConfig:
    """返回 RGB 编码配置。

    数据集图像为 96x128（宽 128px），低于 NVENC H.264 硬件最小宽度
    （145px），h264_nvenc 会在 avcodec_open2 报 EINVAL，无法使用。
    改用 CPU 的 libx264 ultrafast：该分辨率下实测约 6000 fps，
    远超录制需求（30fps x 3 路），且 H.264 兼容性最好。
    """
    return RGBEncoderConfig(
        vcodec="h264",
        pix_fmt="yuv420p",
        g=30,
        crf=23,
        preset="ultrafast",
    )


# frame_queue 中使用的控制标记。object 实例不会与正常的 LeRobot 帧字典冲突。
EARLY_FINISH_EPISODE = object()
EARLY_DISCARD_EPISODE = object()

class SimpleTeleopArm:
    """
    单侧机械臂 VR 增量控制器。

    手柄相邻帧的位置差被映射到末端位置，再通过 SO101 逆运动学
    求出肩关节和肘关节目标。手腕姿态和夹爪则由手柄角度与扣机控制。
    """
    
    def __init__(self, joint_map, initial_obs, kinematics, prefix="right", kp=ARM_CONTROL_KP):
        self.joint_map = joint_map
        self.prefix = prefix
        self.kp = kp
        self.kinematics = kinematics
        
        # 保存启动时的关节位置，键名适配 XLerobot 的 observation 格式。
        self.joint_positions = {
            "shoulder_pan": initial_obs[f"{prefix}_arm_shoulder_pan.pos"],
            "shoulder_lift": initial_obs[f"{prefix}_arm_shoulder_lift.pos"],
            "elbow_flex": initial_obs[f"{prefix}_arm_elbow_flex.pos"],
            "wrist_flex": initial_obs[f"{prefix}_arm_wrist_flex.pos"],
            "wrist_roll": initial_obs[f"{prefix}_arm_wrist_roll.pos"],
            "gripper": initial_obs[f"{prefix}_arm_gripper.pos"],
        }
        
        # VR 增量控制的状态参数（部分为早期调试保留字段）。
        self.last_vr_time = 0.0
        self.vr_deadzone = 0.001  # 预留：VR 最小位移阈值
        self.max_delta_per_frame = 0.005  # 预留：单帧最大位移
        self.tracking_active = False
        
        # 预留的步进参数，当前增量控制不直接使用。
        self.degree_step = 2
        self.xy_step = 0.005
        
        # 将机器人连接后第一次读到的实际姿态保存为本次运行的初始姿态。
        self.initial_pose = self.joint_positions.copy()
        self.target_positions = self.initial_pose.copy()
        self._sync_kinematic_state_to_target()

    def _sync_kinematic_state_to_target(self):
        """使增量 IK 的内部状态与当前关节目标一致。"""
        self.current_x, self.current_y = self.kinematics.forward_kinematics(
            self.target_positions["shoulder_lift"],
            self.target_positions["elbow_flex"],
        )
        # 控制公式为 wrist_flex = -shoulder_lift - elbow_flex + pitch。
        self.pitch = (
            self.target_positions["wrist_flex"]
            + self.target_positions["shoulder_lift"]
            + self.target_positions["elbow_flex"]
        )
        self.last_vr_time = 0.0

    def restore_initial_target(self):
        """恢复本次启动时记录的关节目标，并重建 IK/VR 差分状态。"""
        self.target_positions = self.initial_pose.copy()
        self._sync_kinematic_state_to_target()
        self.reset_tracking_reference()

    @staticmethod
    def _is_grasp_pressed(vr_goal):
        """读取侧握键状态；兼容 grip_active 和 buttons.squeeze 两种字段。"""
        metadata = getattr(vr_goal, "metadata", None) or {}
        buttons = metadata.get("buttons", {}) or {}
        return bool(metadata.get("grip_active", buttons.get("squeeze", False)))

    def _update_tracking_reference(self, vr_goal):
        """只更新 VR 差分基准，不改变任何机械臂目标。"""
        if getattr(vr_goal, "target_position", None) is not None:
            self.prev_vr_pos = np.asarray(vr_goal.target_position, dtype=float).copy()
        if getattr(vr_goal, "wrist_flex_deg", None) is not None:
            self.prev_wrist_flex = float(vr_goal.wrist_flex_deg)
        if getattr(vr_goal, "wrist_roll_deg", None) is not None:
            self.prev_wrist_roll = float(vr_goal.wrist_roll_deg)

    def reset_tracking_reference(self):
        """强制下一次按下 grasp 时以当时手柄姿态作为新基准。"""
        self.tracking_active = False
        for attr in ("prev_vr_pos", "prev_wrist_flex", "prev_wrist_roll"):
            if hasattr(self, attr):
                delattr(self, attr)

    def handle_vr_input(self, vr_goal, gripper_state):
        """
        将一帧 VR 手柄数据转换为机械臂关节目标。

        参数：
            vr_goal: 包含手柄位置、手腕姿态、扣机和摇杆信息的 ControlGoal。
            gripper_state: 兼容旧接口的参数，当前实现未使用。

        该函数只更新 target_positions，不直接向电机发送指令。
        """
        if vr_goal is None:
            return

        metadata = getattr(vr_goal, "metadata", None) or {}

        # 扣机仍可独立控制夹爪，不受侧握追踪开关影响。
        self.target_positions["gripper"] = 45 if metadata.get("trigger", 0) > 0.5 else 0.0
        
        # 有效 VR 目标至少需要 target_position=[x, y, z]（单位：米）。
        if not hasattr(vr_goal, 'target_position') or vr_goal.target_position is None:
            return

        grasp_pressed = self._is_grasp_pressed(vr_goal)
        if not grasp_pressed:
            if self.tracking_active:
                print(f"[{self.prefix}] Grasp released: arm tracking paused")
            self.tracking_active = False
            # 松开期间持续跟随手柄更新基准，但不累计到机械臂目标。
            self._update_tracking_reference(vr_goal)
            return

        if not self.tracking_active:
            self.tracking_active = True
            self._update_tracking_reference(vr_goal)
            print(f"[{self.prefix}] Grasp pressed: arm tracking resumed")
            return
            
        # 取得当前手柄在 VR 坐标系中的位置。
        current_vr_pos = vr_goal.target_position  # [x, y, z]，单位为米。
        
        # 首帧只用于建立差分基准，不生成机械臂动作。
        if not hasattr(self, 'prev_vr_pos'):
            self.prev_vr_pos = current_vr_pos
            return  # 跳过首帧，仅建立差分基准。
        
        # 计算与上一帧的位置差，并按各轴增益放大。
        vr_x = (current_vr_pos[0] - self.prev_vr_pos[0]) * ARM_VR_X_GAIN
        vr_y = (current_vr_pos[1] - self.prev_vr_pos[1]) * ARM_VR_Y_GAIN
        vr_z = (current_vr_pos[2] - self.prev_vr_pos[2]) * ARM_VR_Z_GAIN

        # 调试时可打印三轴差分：
        # print(f'vr_x: {vr_x}, vr_y: {vr_y}, vr_z: {vr_z}')

        # 更新差分基准，供下一帧使用。
        self.prev_vr_pos = current_vr_pos
        
        delta_x = vr_x * ARM_POSITION_SCALE
        delta_y = vr_y * ARM_POSITION_SCALE
        delta_z = vr_z * ARM_POSITION_SCALE
        
        # 限制单帧增量，防止 VR 跟踪跳变导致机械臂突然运动。
        delta_x = max(-ARM_POSITION_DELTA_LIMIT, min(ARM_POSITION_DELTA_LIMIT, delta_x))
        delta_y = max(-ARM_POSITION_DELTA_LIMIT, min(ARM_POSITION_DELTA_LIMIT, delta_y))
        delta_z = max(-ARM_POSITION_DELTA_LIMIT, min(ARM_POSITION_DELTA_LIMIT, delta_z))
        
        self.current_x += -delta_z  # VR Z 轴反向映射到机械臂末端 X。
        self.current_y += delta_y   # VR Y 轴映射到机械臂末端 Y。

        # 使用手柄俯仰角的帧间差值累积末端 pitch。
        if hasattr(vr_goal, 'wrist_flex_deg') and vr_goal.wrist_flex_deg is not None:
            # 第一个有效俯仰角只用于建立基准。
            if not hasattr(self, 'prev_wrist_flex'):
                self.prev_wrist_flex = vr_goal.wrist_flex_deg
                return
            
            # 计算俯仰角增量，并限制单帧角度变化。
            delta_pitch = (vr_goal.wrist_flex_deg - self.prev_wrist_flex) * ARM_ANGLE_SCALE
            delta_pitch = max(-ARM_ANGLE_DELTA_LIMIT, min(ARM_ANGLE_DELTA_LIMIT, delta_pitch))
            self.pitch += delta_pitch
            self.pitch = max(-90, min(90, self.pitch))  # 限制累积俯仰角范围。
            
            # 保存当前俯仰角，供下一帧差分。
            self.prev_wrist_flex = vr_goal.wrist_flex_deg
        
        if hasattr(vr_goal, 'wrist_roll_deg') and vr_goal.wrist_roll_deg is not None:
            # 第一个有效滚转角只用于建立基准。
            if not hasattr(self, 'prev_wrist_roll'):
                self.prev_wrist_roll = vr_goal.wrist_roll_deg
                return
            
            delta_roll = (vr_goal.wrist_roll_deg - self.prev_wrist_roll) * ARM_ANGLE_SCALE
            delta_roll = max(-ARM_ANGLE_DELTA_LIMIT, min(ARM_ANGLE_DELTA_LIMIT, delta_roll))
            
            current_roll = self.target_positions.get("wrist_roll", 0.0)
            new_roll = current_roll + delta_roll
            new_roll = max(-90, min(90, new_roll))  # 限制手腕滚转角范围。
            self.target_positions["wrist_roll"] = new_roll
            
            # 保存当前滚转角，供下一帧差分。
            self.prev_wrist_roll = vr_goal.wrist_roll_deg
        
        # VR X 方向的增量直接控制肩部水平旋转关节。
        if abs(delta_x) > 0.001:  # 过滤过小的跟踪噪声。
            delta_pan = delta_x * ARM_SHOULDER_PAN_SCALE
            delta_pan = max(-ARM_ANGLE_DELTA_LIMIT, min(ARM_ANGLE_DELTA_LIMIT, delta_pan))
            current_pan = self.target_positions.get("shoulder_pan", 0.0)
            new_pan = current_pan + delta_pan
            new_pan = max(-180, min(180, new_pan))  # 限制肩部水平旋转范围。
            self.target_positions["shoulder_pan"] = new_pan
        
        try:
            joint2_target, joint3_target = self.kinematics.inverse_kinematics(self.current_x, self.current_y)
            # 对 IK 结果做一阶低通平滑；系数介于 0~1，越小越平滑。
            alpha = ARM_IK_SMOOTHING
            self.target_positions["shoulder_lift"] = (1-alpha) * self.target_positions.get("shoulder_lift", 0.0) + alpha * joint2_target
            self.target_positions["elbow_flex"] = (1-alpha) * self.target_positions.get("elbow_flex", 0.0) + alpha * joint3_target
        except Exception as e:
            print(f"[{self.prefix}] VR IK failed: {e}")
        
        # 根据肩、肘目标和手柄 pitch 反算腕部俯仰，保持期望末端姿态。
        self.target_positions["wrist_flex"] = (-self.target_positions["shoulder_lift"] - 
                                               self.target_positions["elbow_flex"] + self.pitch)
   
    def p_control_action(self, robot):
        """
        读取当前关节位置，并生成比例（P）位置控制指令。

        返回：
            action: 要传给 robot.send_action() 的关节位置字典。
            obs_pos_suffix: 使用 ``<motor>.pos`` 命名的当前状态，用于写入数据集。
        """
        # 左臂位于 1 号总线，右臂位于 2 号总线。
        if self.prefix=="left":
            obs_raw = sync_read_with_retry(robot.bus1, "Present_Position", robot.left_arm_motors)
        else:
            obs_raw = sync_read_with_retry(robot.bus2, "Present_Position", robot.right_arm_motors)

        obs_pos_suffix = {f"{v}.pos": obs_raw[v] for v in self.joint_map.values()}
        current = {k: obs_raw[v] for k, v in self.joint_map.items()}
        action = {}
        for j in self.target_positions:
            # 比例控制公式：u = 当前位置 + kp × (目标位置 - 当前位置)。
            error = self.target_positions[j] - current[j]
            control = self.kp * error
            action[f"{self.joint_map[j]}.pos"] = current[j] + control
        return action, obs_pos_suffix


def move_arms_to_initial_pose(robot, arms, duration_s=ARM_RESET_DURATION_S):
    """在不录制数据的阶段，用平滑插值让所有启用机械臂同时返回启动姿态。"""
    active_arms = [arm for arm in arms if arm is not None]
    if not active_arms:
        return

    start_positions = {}
    for arm in active_arms:
        bus = robot.bus1 if arm.prefix == "left" else robot.bus2
        motor_names = list(arm.joint_map.values())
        current = sync_read_with_retry(bus, "Present_Position", motor_names)
        start_positions[arm.prefix] = {
            joint: float(current[motor_name])
            for joint, motor_name in arm.joint_map.items()
        }

    print(f"[RESET] Returning arms to startup pose over {duration_s:.1f}s...")
    steps = max(1, int(duration_s * FPS))
    step_period_s = duration_s / steps if duration_s > 0 else 0.0

    for step in range(1, steps + 1):
        step_start_t = time.perf_counter()
        ratio = step / steps
        smooth_ratio = ratio * ratio * (3.0 - 2.0 * ratio)  # smoothstep
        action = {}
        for arm in active_arms:
            for joint, target in arm.initial_pose.items():
                start = start_positions[arm.prefix][joint]
                value = start + (target - start) * smooth_ratio
                action[f"{arm.joint_map[joint]}.pos"] = value
        robot.send_action(action)

        remaining_s = step_period_s - (time.perf_counter() - step_start_t)
        if remaining_s > 0:
            precise_sleep(remaining_s)

    for arm in active_arms:
        arm.restore_initial_target()
    print("[RESET] Arms returned to startup pose.")


class SimpleHeadControl:
    """
    头部两自由度控制器。

    左手柄摇杆 X 轴控制头部水平旋转，Y 轴控制俯仰。目标位置按时间积分，
    因此控制速度不依赖主循环实际帧率，并同时受相对范围和绝对限位保护。
    """
    
    def __init__(self, initial_obs, kp=0.6):
        self.kp = kp
        self.last_update_time = time.monotonic()

        # 以连接机器人时测得的头部姿态为中心，再叠加用户设定的初始偏置。
        startup_yaw = initial_obs.get("head_motor_1.pos", 0.0)
        startup_pitch = initial_obs.get("head_motor_2.pos", 0.0)
        center_yaw = float(np.clip(
            startup_yaw + HEAD_YAW_INITIAL_OFFSET,
            -HEAD_ABSOLUTE_LIMIT,
            HEAD_ABSOLUTE_LIMIT,
        ))
        center_pitch = float(np.clip(
            startup_pitch + HEAD_PITCH_INITIAL_OFFSET,
            -HEAD_ABSOLUTE_LIMIT,
            HEAD_ABSOLUTE_LIMIT,
        ))

        self.initial_positions = {
            "head_motor_1": center_yaw,
            "head_motor_2": center_pitch,
        }
        self.target_positions = {
            **self.initial_positions,
        }
        # 将相对运动范围与绝对安全限位取交集。
        self.position_limits = {
            "head_motor_1": (
                max(-HEAD_ABSOLUTE_LIMIT, center_yaw - HEAD_YAW_RANGE),
                min(HEAD_ABSOLUTE_LIMIT, center_yaw + HEAD_YAW_RANGE),
            ),
            "head_motor_2": (
                max(-HEAD_ABSOLUTE_LIMIT, center_pitch - HEAD_PITCH_RANGE),
                min(HEAD_ABSOLUTE_LIMIT, center_pitch + HEAD_PITCH_RANGE),
            ),
        }

        print(
            f"[HEAD] Initial pose={self.initial_positions}, "
            f"limits={self.position_limits}"
        )

    @staticmethod
    def _apply_deadzone(value):
        """消除摇杆中心漂移，并将死区外的数值重新线性映射到 0~1。"""
        value = float(value)
        if abs(value) <= HEAD_JOYSTICK_DEADZONE:
            return 0.0
        scaled = (abs(value) - HEAD_JOYSTICK_DEADZONE) / (1.0 - HEAD_JOYSTICK_DEADZONE)
        return math.copysign(min(scaled, 1.0), value)

    def handle_vr_input(self, vr_goal):
        """将左手柄摇杆输入积分为头部水平和俯仰目标位置。"""
        # dt 最大限制为 0.1 s，避免程序短暂卡顿后目标位置突然跳变。
        now = time.monotonic()
        dt = min(max(now - self.last_update_time, 0.0), 0.1)
        self.last_update_time = now

        if vr_goal is None:
            return

        metadata = getattr(vr_goal, "metadata", None) or {}
        thumb = metadata.get("thumbstick", {}) or {}
        yaw_input = self._apply_deadzone(thumb.get("x", 0.0)) * HEAD_YAW_DIRECTION
        pitch_input = self._apply_deadzone(thumb.get("y", 0.0)) * HEAD_PITCH_DIRECTION

        # 按“摇杆量 × 最大速度 × 时间间隔”累积目标，然后进行限位。
        yaw_min, yaw_max = self.position_limits["head_motor_1"]
        pitch_min, pitch_max = self.position_limits["head_motor_2"]
        self.target_positions["head_motor_1"] = float(np.clip(
            self.target_positions["head_motor_1"] + yaw_input * HEAD_MAX_SPEED * dt,
            yaw_min,
            yaw_max,
        ))
        self.target_positions["head_motor_2"] = float(np.clip(
            self.target_positions["head_motor_2"] + pitch_input * HEAD_MAX_SPEED * dt,
            pitch_min,
            pitch_max,
        ))

    def move_to_initial_position(self, robot):
        """将头部移动到“启动姿态 + 初始偏置”对应的位置。"""
        print(f"[HEAD] Moving to initial pose: {self.initial_positions} ......")
        self.target_positions = self.initial_positions.copy()
        action, _ = self.p_control_action(robot)
        robot.send_action(action)

    def p_control_action(self, robot):
        """
        读取头部电机当前位置，生成 P 控制指令和数据集状态。

        头部电机 ID 7/8 与左臂使用同一个 bus1，因此从 bus1 读取。
        """
        obs_raw = sync_read_with_retry(robot.bus1, "Present_Position", robot.head_motors)
        action = {}
        obs_pos_suffix = {f"{motor}.pos": value for motor, value in obs_raw.items()}
        for motor in self.target_positions:
            current = obs_raw.get(HEAD_MOTOR_MAP[motor], 0.0)
            error = self.target_positions[motor] - current
            control = self.kp * error
            action[f"{HEAD_MOTOR_MAP[motor]}.pos"] = current + control
        return action, obs_pos_suffix


def _update_base_speed_from_left_joystick(speed_goal, robot) -> None:
    """Use a left-joystick forward/backward motion to change the speed level once.

    The direction is edge-triggered: keeping the stick forward/backward does not
    repeatedly change levels.  WebXR's vertical stick axis is ``y``: pushing
    forward reports a negative value and pulling backward reports a positive
    value.
    """
    metadata = getattr(speed_goal, "metadata", None) or {}
    thumb = metadata.get("thumbstick", {}) or {}
    axis = float(thumb.get("y", 0.0))
    deadzone = BASE_JOYSTICK_DEADZONE
    direction = 1 if axis < -deadzone else -1 if axis > deadzone else 0
    previous_direction = getattr(robot, "_vr_speed_axis_direction", 0)
    if direction and direction != previous_direction:
        old_index = robot.speed_index
        if direction > 0:
            robot.speed_index = min(robot.speed_index + 1, len(robot.speed_levels) - 1)
        else:
            robot.speed_index = max(robot.speed_index - 1, 0)
        if robot.speed_index != old_index:
            speed = robot.speed_levels[robot.speed_index]
            direction_name = "前推升档" if direction > 0 else "后拉降档"
            print(
                f"[BASE] 左摇杆{direction_name}：档位 {robot.speed_index + 1}/"
                f"{len(robot.speed_levels)}，线速度 {speed['linear']:.2f} m/s，"
                f"角速度 {speed['angular']:.0f} deg/s",
                flush=True,
            )
    robot._vr_speed_axis_direction = direction


def get_vr_base_action(vr_goal, robot, speed_goal=None):
    """
    将右手柄摇杆转换为两轮差速底盘动作。

    参数：
        vr_goal: 右手柄 ControlGoal，摇杆数据位于 metadata["thumbstick"]。
        speed_goal: 可选的左手柄 ControlGoal；前推升档，后拉降档。
        robot: 机器人实例，提供按键映射和底盘速度转换函数。

    返回：
        ``{"x.vel": ..., "theta.vel": ...}``，分别为线速度和角速度。
    """
    if speed_goal is not None:
        _update_base_speed_from_left_joystick(speed_goal, robot)

    if vr_goal is None or not hasattr(vr_goal, 'metadata'):
        return {}
    
    # 先将摇杆方向转成机器人的虚拟键盘按键集合。
    pressed_keys = set()

    thumb = vr_goal.metadata.get('thumbstick', {}) or {}
    if thumb:
        # 当前头显将物理前后上报为 X，左右上报为 Y。
        forward_input = float(thumb.get('x', 0.0)) * BASE_FORWARD_DIRECTION
        turn_right_input = float(thumb.get('y', 0.0)) * BASE_TURN_DIRECTION

        # 采用“主轴 + 方向分离死区”策略：
        # - 中心区域不触发任何方向；
        # - 前后轴和左右轴接近时，处于两个方向之间的死区；
        # - 只有明显占优的轴才触发一个方向，避免同时移动和旋转。
        forward_abs = abs(forward_input)
        turn_abs = abs(turn_right_input)
        if max(forward_abs, turn_abs) > BASE_JOYSTICK_DEADZONE:
            if forward_abs >= turn_abs + BASE_DIRECTION_SEPARATION:
                if forward_input > BASE_JOYSTICK_DEADZONE:
                    pressed_keys.add(robot.teleop_keys["forward"])
                elif forward_input < -BASE_JOYSTICK_DEADZONE:
                    pressed_keys.add(robot.teleop_keys["backward"])
            elif turn_abs >= forward_abs + BASE_DIRECTION_SEPARATION:
                if turn_right_input > BASE_JOYSTICK_DEADZONE:
                    pressed_keys.add(robot.teleop_keys["rotate_right"])
                elif turn_right_input < -BASE_JOYSTICK_DEADZONE:
                    pressed_keys.add(robot.teleop_keys["rotate_left"])
    
    # 复用机器人键盘遥控的底盘转换逻辑，生成 x.vel/theta.vel。
    keyboard_keys = np.array(list(pressed_keys))
    base_action = robot._from_keyboard_to_base_action(keyboard_keys) or {}
    
    return base_action


# 底盘线性加减速参数。当前 main() 中的调用已注释，因此这组参数暂不生效。
BASE_ACCELERATION_RATE = 2.0/2   # 速度倍率的每秒增量
BASE_DECELERATION_RATE = 2.5/2   # 速度倍率的每秒减量
BASE_MAX_SPEED = 3.0/2           # 速度倍率上限


def get_vr_speed_control(vr_goal):
    """
    根据右摇杆是否离开中心，计算线性加速/减速的速度倍率。

    持续推动摇杆时，倍率逐渐增加到 BASE_MAX_SPEED；松开后逐渐降到 0。
    返回值需要主循环乘到底盘速度上才会生效，当前该处理在 main() 中未启用。
    """
    global current_base_speed, last_update_time, is_accelerating
    
    # 首次调用时初始化跨帧保存的速度状态。
    if 'current_base_speed' not in globals():
        current_base_speed = 0.0
        last_update_time = time.time()
        is_accelerating = False
    
    current_time = time.time()
    dt = current_time - last_update_time
    last_update_time = current_time
    
    # 检查右摇杆是否超过死区。
    any_base_input_active = False
    if vr_goal and hasattr(vr_goal, 'metadata'):
        thumb = vr_goal.metadata.get('thumbstick', {})
        if thumb:
            thumb_x = thumb.get('x', 0)
            thumb_y = thumb.get('y', 0)
            # 任意一个轴离开中心即认为正在控制底盘。
            any_base_input_active = abs(thumb_x) > 0.2 or abs(thumb_y) > 0.2
    
    if any_base_input_active:
        # 有输入：线性加速。
        if not is_accelerating:
            is_accelerating = True
            print("[BASE] Starting acceleration")
        
        # 根据真实时间间隔积分，使加速不依赖循环帧率。
        current_base_speed += BASE_ACCELERATION_RATE * dt
        current_base_speed = min(current_base_speed, BASE_MAX_SPEED)
        
    else:
        # 无输入：线性减速。
        if is_accelerating:
            is_accelerating = False
            print("[BASE] Starting deceleration")
        
        # 速度倍率最低限制为 0。
        current_base_speed -= BASE_DECELERATION_RATE * dt
        current_base_speed = max(current_base_speed, 0.0)
    
    # 调试输出：非零速度时打印当前倍率。
    if abs(current_base_speed) > 0.01:
        print(f"[BASE] Current speed: {current_base_speed:.2f}")
    
    return current_base_speed

##### 重点 #####
def init_dataset(robot):
    """
    根据当前启用的机械臂、头部和摄像头创建 LeRobot v3.0 数据集。

    action 和 observation.state 共用同一组关节名；摄像头特征则从
    robot._cameras_ft 动态生成，因此启用新摄像头后不需要手写图像 shape。

    数据目录使用时间戳命名。VRMonitor 会将工作目录切换到 XLeVR，因此
    相对路径 ``my_dataset_<timestamp>`` 实际保存在项目的 XLeVR 目录下。
    """
    # 按“左臂（可选）→右臂→头部（可选）”的顺序构建关节特征名。
    recorded_joint_names = []
    if ENABLE_LEFT_HAND:
        recorded_joint_names.extend(f"{motor}.pos" for motor in LEFT_JOINT_MAP.values())
    recorded_joint_names.extend(f"{motor}.pos" for motor in RIGHT_JOINT_MAP.values())
    if ENABLE_HEAD:
        recorded_joint_names.extend(f"{motor}.pos" for motor in HEAD_MOTOR_MAP.values())

    features = {
        "action": {
            "dtype": "float32",
            "shape": (len(recorded_joint_names),),
            "names": recorded_joint_names,
        },
        "observation.state": {
            "dtype": "float32",
            "shape": (len(recorded_joint_names),),
            "names": recorded_joint_names,
        },
    }
    # 将机器人相机特征转换成 observation.images.<camera_name> 数据集特征。
    camera_features = hw_to_dataset_features(robot._cameras_ft, OBS_STR)
    features = {**features, **camera_features}
    import time

    dataset = LeRobotDataset.create(
        repo_id=DATASET_REPO,
        root=f"my_dataset_{time.time()}",
        features=features,
        fps=FPS,
        image_writer_processes=IMAGE_WRITER_PROCESSES,
        image_writer_threads=IMAGE_WRITER_THREADS,
        rgb_encoder=make_rgb_encoder_config(),
        streaming_encoding=True,
        video_per_episode=True,
    )
    return dataset



def get_episode_button_decision(dual_goals):
    """仅读取右手柄：A 保留，B 丢弃。"""
    if not dual_goals:
        return None

    right_goal = dual_goals.get("right")
    metadata = getattr(right_goal, "metadata", None) or {}
    buttons = metadata.get("buttons", {}) or {}
    a_pressed = bool(buttons.get("a", False))
    b_pressed = bool(buttons.get("b", False))

    if b_pressed:
        return "discard"
    if a_pressed:
        return "keep"
    return None


def get_left_episode_control(dual_goals):
    """仅在录制阶段读取左手柄：X 提前结束，Y 立即丢弃并重录本回合。"""
    if not dual_goals:
        return None

    left_goal = dual_goals.get("left")
    metadata = getattr(left_goal, "metadata", None) or {}
    buttons = metadata.get("buttons", {}) or {}

    # WebXR xr-standard 中左 X/Y 在网页端分别归一化为 a/b。
    if bool(buttons.get("b", False)):
        return "early_discard"
    if bool(buttons.get("a", False)):
        return "early_finish"
    return None


def saving_dataset_worker(
    dataset,
    frame_queue,
    episode_decision_queue,
    shutdown_event,
    saving_in_progress_event,
    *, upload_on_completion=True,
):
    """
    后台数据集写入线程。

    主控制循环将已组装的帧放入 frame_queue，该线程负责调用 add_frame()。
    累计到 EPISODE_LEN 帧后调用 save_episode()，达到 NR_OF_EPISODES 后通知主线程退出。

    参数：
        dataset: 由 init_dataset() 创建的 LeRobotDataset。
        frame_queue: 主线程与保存线程之间的帧队列。
        episode_decision_queue: 主线程发送的 ``keep`` 或 ``discard`` 决策。
        shutdown_event: 全局退出事件。
        saving_in_progress_event: episode 已满、等待确认或正在保存时暂停采集的事件。
    """
    completed_all_episodes = False
    try:
        # 将视频文件上限设为 0.001 MB，使每个 episode 生成独立 MP4，
        # 用于回避视频拼接问题。若需要标准 v3.0 聚合存储，可删除这一行。
        dataset.meta.update_chunk_settings(video_files_size_in_mb=0.001)
        recording_dataset = True
        frame_nr = 0
        episode = 0
        # Ctrl+C 后不再排空尚未交给 dataset 的帧；未确认 episode 本来就应当丢弃。
        while not shutdown_event.is_set():
            try:
                # 最多等待 1 秒，以便在队列为空时仍能及时检查退出事件。
                lerobot_frame = frame_queue.get(timeout=1)
            except queue.Empty:
                continue

            if shutdown_event.is_set():
                break

            early_finish = lerobot_frame is EARLY_FINISH_EPISODE
            early_discard = lerobot_frame is EARLY_DISCARD_EPISODE

            if early_discard:
                dataset.clear_episode_buffer(delete_images=True)
                frame_nr = 0
                saving_in_progress_event.clear()
                print(f"[DATASET] Episode {episode} discarded early; restarting this episode.")
                continue

            if not early_finish and recording_dataset:
                dataset.add_frame(lerobot_frame)
                if PRINT_EVERY_DATASET_FRAME:
                    print(f"step {frame_nr} added to dataset")

            if not early_finish:
                frame_nr += 1

            if early_finish or frame_nr == EPISODE_LEN:
                if frame_nr == 0:
                    saving_in_progress_event.clear()
                    print("[DATASET] Ignored early finish because the current episode has no frames.")
                    continue
                saving_in_progress_event.set()
                print(
                    f"[DATASET] Episode {episode} is ready with {frame_nr} frames. "
                    "Press right A to keep it or right B to discard it."
                )

                decision = None
                while decision is None and not shutdown_event.is_set():
                    try:
                        decision = episode_decision_queue.get(timeout=0.1)
                    except queue.Empty:
                        continue

                # Ctrl+C 时由 finally 丢弃尚未确认的缓冲区，不在这里阻塞确认。
                if decision is None:
                    break

                if decision == "discard":
                    dataset.clear_episode_buffer(delete_images=True)
                    print(f"[DATASET] Episode {episode} discarded; recording it again.")
                else:
                    print(f"[DATASET] Saving episode {episode}...")
                    dataset.save_episode()
                    episode += 1
                    print(f"[DATASET] Episode {episode - 1} saved.")

                frame_nr = 0
                saving_in_progress_event.clear()

                if episode >= NR_OF_EPISODES:
                    print("Reached maximum number of episodes. Exiting...")
                    completed_all_episodes = True
                    shutdown_event.set()
                    break
                print(f"Starting episode {episode} recording...")
   
    except Exception as e:
        logger.error(f"Error in dataset saving worker: {e}", exc_info=True)
        shutdown_event.set()
    finally:
        saving_in_progress_event.clear()
        if dataset:
            # 只有明确按 A 的 episode 才能保存；异常或 Ctrl+C 时丢弃未确认帧。
            if dataset.has_pending_frames():
                dataset.clear_episode_buffer(delete_images=True)
                print("[DATASET] Unconfirmed pending episode discarded during shutdown.")
            # 关闭 Parquet/视频写入器并生成完整元数据。Ctrl+C 时不执行网络上传，
            # 否则主线程看起来会长时间卡在 dataset_saving_thread.join()。
            dataset.finalize()
            if completed_all_episodes and upload_on_completion:
                print("[DATASET] All episodes completed; uploading dataset to Hugging Face Hub...")
                dataset.push_to_hub()
            else:
                print("[DATASET] Shutdown complete. Saved episodes remain in the local dataset directory.")


def release_stale_bus_transaction(bus):
    """清除 Ctrl+C 可能遗留的 Feetech SDK 串口忙状态。"""
    if bus is None:
        return
    port_handler = getattr(bus, "port_handler", None)
    if port_handler is None:
        return
    try:
        port_handler.clearPort()
    except Exception:
        pass
    # scservo_sdk 在一次通信开始时将该标志置 True；异步中断可能使它来不及复位。
    port_handler.is_using = False


def safely_disconnect_robot(robot):
    """先解除残留串口事务，再停止底盘并断开机器人，退出错误不向外传播。"""
    if robot is None:
        return

    release_stale_bus_transaction(getattr(robot, "bus1", None))
    release_stale_bus_transaction(getattr(robot, "bus2", None))
    try:
        robot.disconnect()
        return
    except Exception as exc:
        logger.warning(f"Normal robot disconnect failed, trying emergency cleanup: {exc}")

    # 即使一次设备断开失败，也继续关闭另一条总线和所有摄像头。
    for bus_name in ("bus1", "bus2"):
        bus = getattr(robot, bus_name, None)
        if bus is None:
            continue
        release_stale_bus_transaction(bus)
        try:
            if bus.is_connected:
                bus.disconnect(robot.config.disable_torque_on_disconnect)
        except Exception as exc:
            logger.warning(f"Failed to disconnect {bus_name}: {exc}")
            try:
                bus.port_handler.closePort()
            except Exception:
                pass

    for camera_name, camera in getattr(robot, "cameras", {}).items():
        try:
            if camera.is_connected:
                camera.disconnect()
        except Exception as exc:
            logger.warning(f"Failed to disconnect camera {camera_name}: {exc}")


def read_camera_observations(cameras, read_states):
    """读取全部相机；容忍一次异步等待超时，但拒绝重复或长期过期的图像。

    OpenCVCamera.async_read() 等待的是 ``new_frame_event``。多路相机依次读取时，
    即使后台线程仍存有一张刚生成的新图，也可能因为调度延迟在超时时间内没有
    收到事件。因此超时后再检查一次内存中的 latest_frame：时间戳确实更新时可
    安全使用；时间戳未更新则跳过本轮数据，防止把旧图像重复写入数据集。

    返回：
        (camera_obs, missing_names)。missing_names 非空时，调用方应跳过本轮录制。
    """
    camera_obs = {}
    missing_names = []

    for camera_name, camera in cameras.items():
        state = read_states.setdefault(
            camera_name,
            {
                "last_timestamp": None,
                "stall_started_at": None,
                "last_warning_at": 0.0,
            },
        )

        try:
            frame = camera.async_read(timeout_ms=CAMERA_ASYNC_TIMEOUT_MS)
            timestamp = getattr(camera, "latest_timestamp", None)
            state["last_timestamp"] = timestamp
            state["stall_started_at"] = None
            camera_obs[camera_name] = frame
            continue
        except TimeoutError as async_error:
            # async_read 没等到事件不一定表示相机已经停止；检查后台缓存及时间戳。
            try:
                frame = camera.read_latest(max_age_ms=CAMERA_RECENT_FRAME_MAX_AGE_MS)
                timestamp = getattr(camera, "latest_timestamp", None)
            except (TimeoutError, RuntimeError) as latest_error:
                frame = None
                timestamp = getattr(camera, "latest_timestamp", None)
                failure_detail = str(latest_error)
            else:
                failure_detail = str(async_error)

        # 缓存时间戳比上次更新，说明后台线程实际上产生了新帧，可以继续录制。
        if frame is not None and timestamp is not None and timestamp != state["last_timestamp"]:
            state["last_timestamp"] = timestamp
            state["stall_started_at"] = None
            camera_obs[camera_name] = frame
            now = time.perf_counter()
            if now - state["last_warning_at"] >= CAMERA_WARNING_INTERVAL_S:
                logger.warning(
                    "Camera %s missed the async event, using its newly updated buffered frame.",
                    camera_name,
                )
                state["last_warning_at"] = now
            continue

        # 没有新时间戳：不把旧图重复写入数据集，并在持续异常时主动终止录制。
        now = time.perf_counter()
        if state["stall_started_at"] is None:
            state["stall_started_at"] = now
        stalled_for_s = now - state["stall_started_at"]
        missing_names.append(camera_name)

        if now - state["last_warning_at"] >= CAMERA_WARNING_INTERVAL_S:
            logger.warning(
                "Camera %s has no new frame for %.1f s; skipping this recording cycle. %s",
                camera_name,
                stalled_for_s,
                failure_detail,
            )
            state["last_warning_at"] = now

        if stalled_for_s >= CAMERA_STALL_ABORT_S:
            raise RuntimeError(
                f"Camera {camera_name} produced no new frame for {stalled_for_s:.1f} s. "
                "Recording was stopped to avoid saving frozen images. "
                f"Last error: {failure_detail}"
            )

    return camera_obs, missing_names

def main(argv: list[str] | None = None):
    """
    程序入口：初始化机器人、VR 服务和数据集，然后运行 30 Hz 左右的主循环。

    主循环的固定顺序为：
    读取 VR → 更新目标 → 读取电机并生成动作 → 发送动作 →
    读取相机 → 组装数据帧 → 放入后台保存队列 → 精确限制帧率。
    """
    print("XLerobot VR Control Example")
    print("="*50)

    parser = argparse.ArgumentParser(description="XLeRobot VR 双臂数据录制")
    parser.add_argument(
        "--initial-state",
        type=Path,
        default=None,
        help="固定初始姿态 JSON；不指定时使用 XLEROBOT_ORIGINAL_STATE 或修改时间最新文件",
    )
    parser.add_argument(
        "--head-camera-mode",
        choices=("rgb",),
        default="rgb",
        help="头部相机模式；此录制入口仅支持 RGB",
    )
    args = parser.parse_args(argv)

    shutdown_event = threading.Event()           # 通知主循环和保存线程安全退出。
    saving_in_progress_event = threading.Event() # episode 确认及保存期间暂停采集。

    robot, vr_monitor, dataset_saving_thread = None, None, None
    rerun_started = False
    rerun_frame_index = 0

    try:
        # id 必须与校准文件名一致，以复用已保存的电机校准结果。
        robot_config = XLerobot2WheelsConfig(
            id="my_xlerobot_2wheels_lab",
            include_head_motor_features=False,
            cameras=xlerobot_2wheels_cameras_config(head_camera_mode=args.head_camera_mode),
        )
        robot = XLerobot2Wheels(robot_config)
        
        try:
            robot.connect()
            print(f"[MAIN] Successfully connected to robot")
            if robot.is_calibrated:
                print(f"[MAIN] Robot is calibrated and ready to use!")
            else:
                print(f"[MAIN] Robot requires calibration")
        except Exception as e:
            print(f"[MAIN] Failed to connect to robot: {e}")
            print(f"[MAIN] Robot config: {robot_config}")
            print(f"[MAIN] Robot: {robot}")
            traceback.print_exc()
            return

        # 录制前统一恢复到 config/original_state 中的固定姿态。
        state_path, fixed_positions = load_original_state(args.initial_state)
        print(f"[POSE] Using original state file: {state_path}")
        move_robot_to_original_state(robot, fixed_positions, duration_s=ARM_RESET_DURATION_S, fps=FPS)
        
        # 初始化 VR Monitor，并在 daemon 线程中运行 HTTPS/WebSocket 服务。
        print("🔧 Initializing VR monitor...")
        vr_monitor = VRMonitor()
        if not vr_monitor.initialize():
            print("❌ VR monitor initialization failed")
            return
        print("🚀 Starting VR monitoring...")
        vr_thread = threading.Thread(target=lambda: asyncio.run(vr_monitor.start_monitoring()), daemon=True)
        vr_thread.start()
        print("✅ VR system ready")

        # 先读取一次完整 observation，用来初始化左右臂和头部控制器。
        obs = robot.get_observation()
        kin_left = SO101Kinematics()
        kin_right = SO101Kinematics()
        left_arm = SimpleTeleopArm(LEFT_JOINT_MAP, obs, kin_left, prefix="left") if ENABLE_LEFT_HAND else None
        right_arm = SimpleTeleopArm(RIGHT_JOINT_MAP, obs, kin_right, prefix="right")
        head_control = SimpleHeadControl(obs) if ENABLE_HEAD else None

        # 双臂以连接后第一次读取到的实际姿态作为本次运行的初始姿态，不再自动回零。
        if left_arm is not None:
            print(f"[left] Startup pose captured: {left_arm.initial_pose}")
        print(f"[right] Startup pose captured: {right_arm.initial_pose}")

        # 头部仍使用“启动姿态 + 配置偏置”。
        if ENABLE_HEAD and head_control:
            head_control.move_to_initial_position(robot)
        
        # 创建帧队列和数据集，然后启动后台保存线程。
        print("Starting VR control loop.")
        frame_queue = queue.Queue()
        episode_decision_queue = queue.Queue(maxsize=1)
        dataset = init_dataset(robot)

        # 可视化只是观测界面；初始化失败不应阻止机器人控制和数据录制。
        if ENABLE_OBSERVATION_RERUN:
            try:
                init_rerun(
                    session_name="xlerobot_vr_observation_only",
                    ip=RERUN_SERVER_IP,
                    port=RERUN_SERVER_PORT,
                )
                rerun_started = True
                if RERUN_SERVER_IP and RERUN_SERVER_PORT:
                    print(
                        "[RERUN] Observation-only stream connected to "
                        f"{RERUN_SERVER_IP}:{RERUN_SERVER_PORT}"
                    )
                else:
                    print("[RERUN] Observation-only viewer started")
            except Exception as e:
                logger.warning(f"Rerun initialization failed; recording will continue without visualization: {e}")

        thread_args = (
            dataset,
            frame_queue,
            episode_decision_queue,
            shutdown_event,
            saving_in_progress_event,
        )
        # daemon=True 只作为最终保险；正常情况下 finally 会等待它完成本地收尾。
        dataset_saving_thread = threading.Thread(target=saving_dataset_worker, args=thread_args, daemon=True)
        dataset_saving_thread.start()

        episode_frame_nr = 0
        confirmation_buttons_released = False
        confirmation_prompt_shown = False
        episode_reset_done = False
        camera_read_states = {}
        left_episode_buttons_released = True
        consecutive_motor_read_failures = 0

        while not shutdown_event.is_set():
            # Episode 满后停止采集，先复位双臂，再等待一次 A/B 确认操作。
            if saving_in_progress_event.is_set():
                if not episode_reset_done:
                    move_arms_to_initial_pose(robot, (left_arm, right_arm))
                    episode_reset_done = True

                if not confirmation_prompt_shown:
                    print("[EPISODE] Arms reset. Right A = keep, Right B = discard")
                    confirmation_prompt_shown = True

                confirmation_goals = vr_monitor.get_latest_goal_nowait()
                decision = get_episode_button_decision(confirmation_goals)

                # 防止 episode 结束前已经按住的按钮被误认为本次确认。
                if not confirmation_buttons_released:
                    if decision is None:
                        confirmation_buttons_released = True
                elif decision is not None:
                    episode_decision_queue.put(decision)
                    print(
                        "[EPISODE] Keep requested with right A."
                        if decision == "keep"
                        else "[EPISODE] Discard requested with right B."
                    )
                    # 确认期间手柄可能已经移动；恢复采集后必须重新建立追踪基准。
                    if left_arm is not None:
                        left_arm.reset_tracking_reference()
                    right_arm.reset_tracking_reference()

                    while saving_in_progress_event.is_set() and not shutdown_event.is_set():
                        time.sleep(0.02)
                    confirmation_buttons_released = False
                    confirmation_prompt_shown = False
                    episode_reset_done = False

                time.sleep(0.02)
                continue

            # 保存线程异常退出或其他路径清除了暂停事件时，也允许下一集重新复位。
            episode_reset_done = False
            
            start_loop_t = time.perf_counter()

            # 非阻塞地取得最新的左右手柄目标。
            dual_goals = vr_monitor.get_latest_goal_nowait()
            left_goal = dual_goals.get("left") if dual_goals else None
            right_goal = dual_goals.get("right") if dual_goals else None
            # VR 尚未连接或暂无数据时，短暂等待后重试。
            if dual_goals is None:
                time.sleep(0.01)  # 等待 10 ms，避免空转占满 CPU。
                continue

            # 左 X/Y 只负责录制过程中的回合控制，并使用“松开后才能再次触发”的沿检测。
            left_episode_control = get_left_episode_control(dual_goals)
            if left_episode_control is None:
                left_episode_buttons_released = True
            elif left_episode_buttons_released:
                left_episode_buttons_released = False
                episode_frame_nr = 0
                saving_in_progress_event.set()

                if left_episode_control == "early_finish":
                    frame_queue.put(EARLY_FINISH_EPISODE)
                    print("[EPISODE] Left X pressed: ending the current episode early.")
                    continue

                # 左 Y 不进入右手柄确认阶段：按队列顺序丢弃已采集帧，同时立即复位双臂。
                frame_queue.put(EARLY_DISCARD_EPISODE)
                print("[EPISODE] Left Y pressed: discarding and restarting the current episode.")
                move_arms_to_initial_pose(robot, (left_arm, right_arm))
                if left_arm is not None:
                    left_arm.reset_tracking_reference()
                right_arm.reset_tracking_reference()
                while saving_in_progress_event.is_set() and not shutdown_event.is_set():
                    time.sleep(0.02)
                confirmation_buttons_released = False
                confirmation_prompt_shown = False
                episode_reset_done = False
                continue

            # 左/右手柄位姿控制对应机械臂；左手柄摇杆额外控制头部。
            if ENABLE_LEFT_HAND and left_arm:
                left_arm.handle_vr_input(left_goal, gripper_state=None)
            right_arm.handle_vr_input(right_goal, gripper_state=None)
            if ENABLE_HEAD and head_control:
                head_control.handle_vr_input(left_goal)
            
            # 同步读取当前关节位置，生成左臂、右臂和头部 P 控制指令。
            try:
                left_action, left_obs = left_arm.p_control_action(robot) if (ENABLE_LEFT_HAND and left_arm is not None) else ({}, {})
                right_action, right_obs = right_arm.p_control_action(robot)
                head_action, head_obs = head_control.p_control_action(robot) if (ENABLE_HEAD and head_control) else ({}, {})
            except ConnectionError as exc:
                consecutive_motor_read_failures += 1
                if consecutive_motor_read_failures >= MOTOR_READ_MAX_CONSECUTIVE_FAILURES:
                    raise RuntimeError(
                        "Motor bus read failed for "
                        f"{consecutive_motor_read_failures} consecutive frames; "
                        "stopping recording for safety."
                    ) from exc
                logger.warning(
                    "Motor feedback read failed (%d/%d); skipping this frame and retrying: %s",
                    consecutive_motor_read_failures,
                    MOTOR_READ_MAX_CONSECUTIVE_FAILURES,
                    exc,
                )
                precise_sleep(1 / FPS - (time.perf_counter() - start_loop_t))
                continue
            consecutive_motor_read_failures = 0

            # 右手柄摇杆控制两轮底盘的前后运动和左右转向。
            # base_action = get_vr_base_action(right_goal, robot)
            # 如需线性加减速，可恢复下面代码，并将倍率乘到底盘速度上。
            # speed_multiplier = get_vr_speed_control(right_goal)
            
            # if base_action:
            #     for key in base_action:
            #         if 'vel' in key or 'velocity' in key:  
                        # base_action[key] *= speed_multiplier 

            # 合并所有子系统指令，由 robot.send_action() 按键名分发到对应电机/底盘。
            # action = {**left_action, **right_action, **head_action, **base_action}
            action = {**left_action, **right_action, **head_action}

            robot.send_action(action)
            
            # 从全部相机取得新图像。一次瞬时超时只跳过当前数据帧；持续 3 秒
            # 没有新图像才停止，以免整个 episode 被偶发 USB 抖动中断。
            camera_obs, missing_cameras = read_camera_observations(
                robot.cameras,
                camera_read_states,
            )
            if missing_cameras:
                precise_sleep(1 / FPS - (time.perf_counter() - start_loop_t))
                continue

            # 底盘动作当前没有纳入 action 数据集特征；此处只记录双臂与头部位置。
            # build_dataset_frame() 会按 dataset.features 中的 names 将字典排列成定长向量。
            action_features = {**left_action, **right_action, **head_action}
            obs_features = {**left_obs, **right_obs, **head_obs, **camera_obs}
            action_frame = build_dataset_frame(dataset.features, action_features, prefix=ACTION)
            observation_frame = build_dataset_frame(dataset.features, obs_features, prefix=OBS_STR)
            lerobot_frame = {**observation_frame, **action_frame, "task": TASK}
            # 主线程只入队，磁盘和视频编码工作由后台线程处理。
            frame_queue.put(lerobot_frame)
            episode_frame_nr += 1
            if episode_frame_nr >= EPISODE_LEN:
                # 主线程在精确入队 EPISODE_LEN 帧后立即停止，避免下一集帧提前进入队列。
                episode_frame_nr = 0
                saving_in_progress_event.set()

            # 严格复用当前帧已记录的 observation；不向 Rerun 发送 action 或 VR 目标。
            # 先将帧放入保存队列，使可视化异常不会丢失当前数据帧。
            if rerun_started and rerun_frame_index % RERUN_LOG_EVERY_N_FRAMES == 0:
                try:
                    log_rerun_data(
                        observation=obs_features,
                        action=None,
                        compress_images=RERUN_COMPRESS_IMAGES,
                    )
                except Exception as e:
                    logger.warning(f"Rerun logging stopped; dataset recording is unaffected: {e}")
                    rerun_started = False
            rerun_frame_index += 1

            # 补齐本轮剩余时间，使控制与采集频率稳定在 FPS。
            dt_s = time.perf_counter() - start_loop_t
            precise_sleep(1 / FPS - dt_s)
        
    except KeyboardInterrupt:
        print("\n[MAIN] Ctrl+C received; stopping motors and discarding the unconfirmed episode...")
    except Exception as e:
        print(f"Program execution failed: {e}")
        traceback.print_exc()
        
    finally:
        # 先停止硬件，再等待视频编码和上传，避免保存期间机械臂仍保持控制循环状态。
        shutdown_event.set()

        safely_disconnect_robot(robot)

        if dataset_saving_thread and dataset_saving_thread.is_alive():
            print(
                "[MAIN] Waiting up to "
                f"{DATASET_SHUTDOWN_TIMEOUT_S:.0f}s for local dataset cleanup..."
            )
            try:
                dataset_saving_thread.join(timeout=DATASET_SHUTDOWN_TIMEOUT_S)
            except KeyboardInterrupt:
                logger.warning("Second Ctrl+C received; skipping the remaining dataset cleanup.")
            if dataset_saving_thread.is_alive():
                logger.warning(
                    "Dataset cleanup did not finish within %.0f s; forcing process exit. "
                    "The unconfirmed episode may leave temporary image files, but confirmed episodes are retained.",
                    DATASET_SHUTDOWN_TIMEOUT_S,
                )

        if rerun_started:
            try:
                # 先断开 gRPC sink，再关闭 SDK，避免解释器退出时再次 flush 已断开的连接。
                import rerun as rr
                rr.disconnect()
                shutdown_rerun()
            except Exception as e:
                logger.warning(f"Rerun shutdown failed: {e}")

if __name__ == "__main__":
    main()
