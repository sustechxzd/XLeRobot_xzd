#!/usr/bin/env python3
"""XLerobot 双臂两轮移动底盘 VR 遥操与 LeRobot 数据集采集程序（头部深度版）。

与 ``8_vr_teleop_with_dataset_recording_mobile.py`` 的差异：

* 同时录制 OpenCV 头部 RGB 和 RealSense depth-only 深度流；
* RealSense 使用 ``use_rgb=False, use_depth=True`` 和官方 Hole Filling，
  数据集特征由 ``hw_to_dataset_features`` 生成 ``(H, W, 1)`` 并带
  ``info["is_depth_map"] = True`` 标记；
* 读帧时对 depth-only 相机改调 ``async_read_depth()`` / ``read_latest_depth()``，
  原始 ``uint16`` 毫米深度帧直接写入数据集；
* 数据集使用 lerobot 的深度编码链路（``DepthEncoderConfig``，12bit 量化 +
  HEVC gray12le 无损），量化参数记录进 ``info.json``，读取时可反量化还原；
* 额外生成 ``head_depth_preview`` 伪彩色 H.264 视频，供普通 MP4 播放器查看；
* rerun 可视化对 ``(H, W, 1)`` 帧自动按 DepthImage 显示。

其余控制、底盘、episode 管理逻辑完全复用移动版脚本（运行时打补丁，不改原文件）。
"""

from __future__ import annotations

import importlib.util
import logging
from pathlib import Path
import sys
import time

import cv2
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[2]
SOFTWARE_SRC = PROJECT_ROOT / "software" / "src"
for import_root in (SOFTWARE_SRC, PROJECT_ROOT):
    if str(import_root) not in sys.path:
        sys.path.insert(0, str(import_root))

from lerobot.configs.video import DepthEncoderConfig


def _load_mobile_recording_module():
    """加载移动版录制脚本，但不执行它的 main()。"""
    path = Path(__file__).with_name("8_vr_teleop_with_dataset_recording_mobile.py")
    spec = importlib.util.spec_from_file_location("_xlerobot_vr_recording_mobile", path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Could not load the mobile VR recording script: {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


MOBILE = _load_mobile_recording_module()
BASE = MOBILE.BASE

LeRobotDataset = BASE.LeRobotDataset
ACTION = BASE.ACTION
OBS_STR = BASE.OBS_STR
hw_to_dataset_features = BASE.hw_to_dataset_features

LEFT_JOINT_MAP = BASE.LEFT_JOINT_MAP
RIGHT_JOINT_MAP = BASE.RIGHT_JOINT_MAP
BASE_FEATURE_NAMES = MOBILE.BASE_FEATURE_NAMES
ENABLE_LEFT_HAND = MOBILE.ENABLE_LEFT_HAND
DATASET_REPO = BASE.DATASET_REPO
FPS = BASE.FPS
IMAGE_WRITER_PROCESSES = BASE.IMAGE_WRITER_PROCESSES
IMAGE_WRITER_THREADS = BASE.IMAGE_WRITER_THREADS

CAMERA_ASYNC_TIMEOUT_MS = BASE.CAMERA_ASYNC_TIMEOUT_MS
CAMERA_RECENT_FRAME_MAX_AGE_MS = BASE.CAMERA_RECENT_FRAME_MAX_AGE_MS
CAMERA_WARNING_INTERVAL_S = BASE.CAMERA_WARNING_INTERVAL_S
CAMERA_STALL_ABORT_S = BASE.CAMERA_STALL_ABORT_S

# 深度量化范围（米）。室内桌面操作场景收窄到 0.1~3 m 以提高近场量化精度；
# 超出范围的像素会被裁剪到端点。use_log/shift 沿用 DepthEncoderConfig 默认值。
DEPTH_MIN_M = 0.1
DEPTH_MAX_M = 3.0
DEPTH_PREVIEW_SUFFIX = "_preview"

logger = logging.getLogger(__name__)


def _is_depth_only_camera(camera) -> bool:
    """RealSense depth-only 相机有 use_depth/use_rgb 属性；OpenCV 相机没有。"""
    return getattr(camera, "use_depth", False) and not getattr(camera, "use_rgb", True)


def make_depth_preview(depth_frame: np.ndarray) -> np.ndarray:
    """Convert uint16 metric depth to a playable RGB visualization."""
    depth = np.squeeze(depth_frame)
    min_mm = DEPTH_MIN_M * 1000.0
    max_mm = DEPTH_MAX_M * 1000.0
    valid = (depth > 0) & (depth < np.iinfo(np.uint16).max)

    normalized = np.zeros(depth.shape, dtype=np.uint8)
    normalized[valid] = np.clip(
        (depth[valid].astype(np.float32) - min_mm) * 255.0 / (max_mm - min_mm),
        0,
        255,
    ).astype(np.uint8)
    preview_bgr = cv2.applyColorMap(255 - normalized, cv2.COLORMAP_TURBO)
    preview_bgr[~valid] = 0
    return cv2.cvtColor(preview_bgr, cv2.COLOR_BGR2RGB)


def _store_camera_frame(camera_obs, camera_name, frame, depth_only):
    camera_obs[camera_name] = frame
    if depth_only:
        camera_obs[f"{camera_name}{DEPTH_PREVIEW_SUFFIX}"] = make_depth_preview(frame)


def read_camera_observations(cameras, read_states):
    """深度感知的相机读取：depth-only 相机走 async_read_depth/read_latest_depth。

    超时兜底与停滞处理逻辑与基础脚本一致：超时后检查缓存时间戳，确实更新时
    安全复用新帧；持续无新帧则跳过本轮，长期停滞主动终止录制。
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
        depth_only = _is_depth_only_camera(camera)

        try:
            if depth_only:
                frame = camera.async_read_depth(timeout_ms=CAMERA_ASYNC_TIMEOUT_MS)
            else:
                frame = camera.async_read(timeout_ms=CAMERA_ASYNC_TIMEOUT_MS)
            if depth_only and not (frame.ndim == 3 and frame.shape[-1] == 1):
                raise RuntimeError(
                    f"Depth camera {camera_name} returned shape {frame.shape}, expected (H, W, 1). "
                    "Check that the RealSense config does not apply a color_mode conversion "
                    "(color_mode must not be BGR when use_rgb=False)."
                )
            timestamp = getattr(camera, "latest_timestamp", None)
            state["last_timestamp"] = timestamp
            state["stall_started_at"] = None
            _store_camera_frame(camera_obs, camera_name, frame, depth_only)
            continue
        except TimeoutError as async_error:
            try:
                if depth_only:
                    frame = camera.read_latest_depth(max_age_ms=CAMERA_RECENT_FRAME_MAX_AGE_MS)
                else:
                    frame = camera.read_latest(max_age_ms=CAMERA_RECENT_FRAME_MAX_AGE_MS)
                timestamp = getattr(camera, "latest_timestamp", None)
            except (TimeoutError, RuntimeError) as latest_error:
                frame = None
                timestamp = getattr(camera, "latest_timestamp", None)
                failure_detail = str(latest_error)
            else:
                failure_detail = str(async_error)

        if frame is not None and timestamp is not None and timestamp != state["last_timestamp"]:
            state["last_timestamp"] = timestamp
            state["stall_started_at"] = None
            _store_camera_frame(camera_obs, camera_name, frame, depth_only)
            now = time.perf_counter()
            if now - state["last_warning_at"] >= CAMERA_WARNING_INTERVAL_S:
                logger.warning(
                    "Camera %s missed the async event, using its newly updated buffered frame.",
                    camera_name,
                )
                state["last_warning_at"] = now
            continue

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
                f"Camera {camera_name} stalled for {stalled_for_s:.1f} s; aborting recording."
            )

    return camera_obs, missing_names


def make_depth_encoder_config() -> DepthEncoderConfig:
    """深度视频编码配置：HEVC gray12le 无损 + 对数量化到 12bit。"""
    return DepthEncoderConfig(
        depth_min=DEPTH_MIN_M,
        depth_max=DEPTH_MAX_M,
    )


def init_dataset(robot):
    """创建双臂 + 差速底盘 + 头部深度相机的数据集，不包含头部电机。"""
    recorded_names = []
    if ENABLE_LEFT_HAND:
        recorded_names.extend(f"{motor}.pos" for motor in LEFT_JOINT_MAP.values())
    recorded_names.extend(f"{motor}.pos" for motor in RIGHT_JOINT_MAP.values())
    recorded_names.extend(BASE_FEATURE_NAMES)

    features = {
        "action": {"dtype": "float32", "shape": (len(recorded_names),), "names": recorded_names},
        "observation.state": {
            "dtype": "float32",
            "shape": (len(recorded_names),),
            "names": recorded_names,
        },
    }
    # _cameras_ft 对 depth-only 相机给出 (H, W, 1)，
    # hw_to_dataset_features 据此标记 info["is_depth_map"] = True，
    # dataset writer 会把它路由到 depth_encoder 而不是 rgb_encoder。
    camera_features = dict(robot._cameras_ft)
    for camera_name, shape in robot._cameras_ft.items():
        if shape[-1] == 1:
            camera_features[f"{camera_name}{DEPTH_PREVIEW_SUFFIX}"] = (*shape[:2], 3)
    features.update(hw_to_dataset_features(camera_features, OBS_STR))
    dataset = LeRobotDataset.create(
        repo_id=DATASET_REPO,
        root=f"my_dataset_mobile_depth_{time.time()}",
        features=features,
        fps=FPS,
        image_writer_processes=IMAGE_WRITER_PROCESSES,
        image_writer_threads=IMAGE_WRITER_THREADS,
        rgb_encoder=BASE.make_rgb_encoder_config(),
        depth_encoder=make_depth_encoder_config(),
        streaming_encoding=True,
        video_per_episode=True,
    )
    return dataset


# 移动版 main() 通过模块全局名解析这两个函数，运行时替换即可复用全部流程。
MOBILE.read_camera_observations = read_camera_observations
MOBILE.init_dataset = init_dataset

if __name__ == "__main__":
    MOBILE.main(default_head_camera_mode="rgbd")
