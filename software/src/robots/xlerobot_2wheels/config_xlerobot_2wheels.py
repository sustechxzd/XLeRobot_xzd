# Copyright 2024 The HuggingFace Inc. team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

from dataclasses import dataclass, field
from pathlib import Path

from lerobot.cameras.configs import CameraConfig, ColorMode, Cv2Backends, Cv2Rotation
from lerobot.cameras.opencv.configuration_opencv import OpenCVCameraConfig
from lerobot.cameras.realsense import RealSenseCamera, RealSenseCameraConfig

from ..config import RobotConfig


# XLeRobot 本机 USB 拓扑映射。
#
# 字典的值是用于拼接 /dev/v4l/by-path 路径的片段：
#   电脑上游路径 + Hub 下游端口 + ":1.0-video-index0"
#
# 当前观测到：Hub A 接在 L1，Hub B 接在 R1；R2 目前没有设备，
# 因此没有可推断的实际 ID_PATH，保持为 None，避免误填路径。
COMPUTER_UPSTREAM_USB_PATHS: dict[str, str | None] = {
    "L1": "pci-0000:09:00.4-usb-0:1",
    "R1": "pci-0000:07:00.3-usb-0:2",
    "R2": None,
}

HUB_A_USB_PATHS: dict[str, str] = {
    "thinkplus1": ".1",
    "thinkplus2": ".2",
    "thinkplus3": ".3",
    "thinkplus4": ".4",
}

HUB_B_USB_PATHS: dict[str, str] = {
    "ugreen1": ".1",
    "ugreen2": ".2",
    "ugreen3": ".3",
    "ugreen4": ".4",
}


# 相机路径的唯一来源：不依赖易变化的 /dev/videoN 编号。
LEFT_WRIST_CAMERA_PATH = Path(
    "/dev/v4l/by-path/"
    f"{COMPUTER_UPSTREAM_USB_PATHS['L1']}"
    f"{HUB_A_USB_PATHS['thinkplus4']}:1.0-video-index0"
)
HEAD_CAMERA_PATH = Path(
    "/dev/v4l/by-path/"
    f"{COMPUTER_UPSTREAM_USB_PATHS['L1']}"
    f"{HUB_A_USB_PATHS['thinkplus3']}:1.0-video-index0"
)
RIGHT_WRIST_CAMERA_PATH = Path(
    "/dev/v4l/by-path/"
    f"{COMPUTER_UPSTREAM_USB_PATHS['R1']}"
    f"{HUB_B_USB_PATHS['ugreen1']}:1.0-video-index0"
)

HEAD_CAMERA_SERIAL_NUMBER = "948122072898"


def xlerobot_2wheels_cameras_config(head_camera_mode: str = "rgb") -> dict[str, CameraConfig]:
    if head_camera_mode not in {"rgb", "depth", "rgbd"}:
        raise ValueError("head_camera_mode must be 'rgb', 'depth', or 'rgbd'.")

    cameras = {
        "left_wrist": OpenCVCameraConfig(
            index_or_path=LEFT_WRIST_CAMERA_PATH,
            fps=30,
            width=640,
            height=480,
            rotation=Cv2Rotation.NO_ROTATION,
            fourcc="MJPG",
            backend=Cv2Backends.V4L2,
        ),

        "right_wrist": OpenCVCameraConfig(
            index_or_path=RIGHT_WRIST_CAMERA_PATH,
            fps=30,
            width=640,
            height=480,
            rotation=Cv2Rotation.NO_ROTATION,
            fourcc="MJPG",
            backend=Cv2Backends.V4L2,
        ),

    }

    if head_camera_mode in {"rgb", "rgbd"}:
        rgb_key = "head" if head_camera_mode == "rgb" else "head_rgb"
        cameras[rgb_key] = OpenCVCameraConfig(
            index_or_path=HEAD_CAMERA_PATH,
            fps=30,
            width=640,
            height=480,
            rotation=Cv2Rotation.NO_ROTATION,
            fourcc="MJPG",
            backend=Cv2Backends.V4L2,
        )

    if head_camera_mode in {"depth", "rgbd"}:
        depth_key = "head" if head_camera_mode == "depth" else "head_depth"
        cameras[depth_key] = RealSenseCameraConfig(
            serial_number_or_name=HEAD_CAMERA_SERIAL_NUMBER,
            fps=30,
            width=640,
            height=480,
            color_mode=ColorMode.RGB,
            rotation=Cv2Rotation.NO_ROTATION,
            use_rgb=False,
            use_depth=True,
            use_depth_stabilization=True,
            use_depth_hole_filling=True,
            depth_hole_filling_mode=2,
            warmup_s=5,
        )

    return cameras


@RobotConfig.register_subclass("xlerobot_2wheels")
@dataclass
class XLerobot2WheelsConfig(RobotConfig):
    
    port1: str = "/dev/ttyACM0"  # port to connect to the left arm and head motor bus (so101; head camera unused)
    port2: str = "/dev/ttyACM1"  # port to connect to the right arm and 2-wheel bus
    disable_torque_on_disconnect: bool = True

    # `max_relative_target` limits the magnitude of the relative positional target vector for safety purposes.
    # Set this to a positive scalar to have the same value for all motors, or a list that is the same length as
    # the number of motors in your follower arms.
    max_relative_target: float | dict[str, float] | None = None

    cameras: dict[str, CameraConfig] = field(default_factory=xlerobot_2wheels_cameras_config)

    # Set to `True` for backward compatibility with previous policies/dataset
    use_degrees: bool = False

    # Whether head motor positions are exposed as policy state/action features.
    # The head camera remains available regardless of this setting.
    include_head_motor_features: bool = True

    # Differential drive parameters
    wheel_radius: float = 0.05  # Wheel radius in meters
    wheelbase: float = 0.25     # Distance between left and right wheels in meters

    teleop_keys: dict[str, str] = field(
        default_factory=lambda: {
            # Movement (differential drive)
            "forward": "i",
            "backward": "k",
            "rotate_left": "u",
            "rotate_right": "o",
            # Speed control
            "speed_up": "n",
            "speed_down": "m",
            # quit teleop
            "quit": "b",
        }
    )



@dataclass
class XLerobot2WheelsHostConfig:
    # Network Configuration
    port_zmq_cmd: int = 5555
    port_zmq_observations: int = 5556

    # Duration of the application
    connection_time_s: int = 3600

    # Watchdog: stop the robot if no command is received for over 0.5 seconds.
    watchdog_timeout_ms: int = 500

    # If robot jitters decrease the frequency and monitor cpu load with `top` in cmd
    max_loop_freq_hz: int = 30

@RobotConfig.register_subclass("xlerobot_2wheels_client")
@dataclass
class XLerobot2WheelsClientConfig(RobotConfig):
    # Network Configuration
    remote_ip: str
    port_zmq_cmd: int = 5555
    port_zmq_observations: int = 5556

    # Differential drive parameters
    wheel_radius: float = 0.05  # Wheel radius in meters
    wheelbase: float = 0.25     # Distance between left and right wheels in meters

    teleop_keys: dict[str, str] = field(
        default_factory=lambda: {
            # Movement (differential drive)
            "forward": "i",
            "backward": "k",
            "rotate_left": "u",
            "rotate_right": "o",
            # Speed control
            "speed_up": "n",
            "speed_down": "m",
            # quit teleop
            "quit": "b",
        }
    )

    cameras: dict[str, CameraConfig] = field(default_factory=xlerobot_2wheels_cameras_config)

    polling_timeout_ms: int = 15
    connect_timeout_s: int = 5
