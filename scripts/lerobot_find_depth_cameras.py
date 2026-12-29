#!/usr/bin/env python3

"""Capture one RealSense depth frame and save a viewable depth image."""

from pathlib import Path

import cv2
import numpy as np
import pyrealsense2 as rs


CAMERA_SERIAL = "948122072898"
OUTPUT_PATH = Path(__file__).resolve().parents[1] / "outputs" / "captured_images" / "depth.png"

# Intel RealSense 官方孔洞填补滤波器。
ENABLE_HOLE_FILLING = True
# 0=从左侧填充，1=使用周围最远值，2=使用周围最近值。
HOLES_FILL_MODE = 1


def colorize_depth(depth: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Convert a uint16 Z16 frame to a viewable color image."""
    valid_mask = (depth > 0) & (depth < np.iinfo(np.uint16).max)
    valid_depth = depth[valid_mask]
    if valid_depth.size == 0:
        raise RuntimeError("深度帧中没有有效数据，请检查镜头遮挡、距离和红外环境。")

    # Ignore a few extreme pixels so the useful distance range remains visible.
    near, far = np.percentile(valid_depth, (2, 98))
    if far <= near:
        far = near + 1

    normalized = np.zeros(depth.shape, dtype=np.uint8)
    normalized[valid_mask] = np.clip(
        (depth[valid_mask].astype(np.float32) - near) * 255.0 / (far - near),
        0,
        255,
    ).astype(np.uint8)

    colorized = cv2.applyColorMap(normalized, cv2.COLORMAP_TURBO)
    colorized[~valid_mask] = 0
    return colorized, valid_depth


def main() -> None:
    pipeline = rs.pipeline()
    config = rs.config()
    config.enable_device(CAMERA_SERIAL)
    config.enable_stream(rs.stream.depth, 640, 480, rs.format.z16, 30)
    hole_filling = rs.hole_filling_filter()
    if ENABLE_HOLE_FILLING:
        hole_filling.set_option(rs.option.holes_fill, HOLES_FILL_MODE)

    try:
        pipeline.start(config)
        # 等待自动曝光和深度匹配稳定，避免保存第一帧的异常结果。
        frames = None
        for _ in range(30):
            frames = pipeline.wait_for_frames()
        if frames is None:
            raise RuntimeError("没有收到 RealSense 深度帧")

        depth_frame = frames.get_depth_frame()
        if not depth_frame:
            raise RuntimeError("当前帧不包含深度流")
        if ENABLE_HOLE_FILLING:
            depth_frame = hole_filling.process(depth_frame)

        depth = np.asanyarray(depth_frame.get_data()).copy()
        if depth.ndim != 2 or depth.dtype != np.uint16:
            raise RuntimeError(f"深度帧格式异常：shape={depth.shape}, dtype={depth.dtype}")

        colorized, valid_depth = colorize_depth(depth)
        OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
        if not cv2.imwrite(str(OUTPUT_PATH), colorized):
            raise RuntimeError(f"无法写入图片：{OUTPUT_PATH}")

        center_depth = int(depth[depth.shape[0] // 2, depth.shape[1] // 2])
        print(f"深度帧：shape={depth.shape}, dtype={depth.dtype}")
        print(f"有效像素：{valid_depth.size}/{depth.size} ({valid_depth.size / depth.size:.1%})")
        print(f"有效深度范围：{int(valid_depth.min())}~{int(valid_depth.max())} mm")
        print(f"中心点原始深度值：{center_depth} mm（0 表示该点无有效深度）")
        print(f"深度图片已保存：{OUTPUT_PATH}")
    finally:
        pipeline.stop()


if __name__ == "__main__":
    main()
