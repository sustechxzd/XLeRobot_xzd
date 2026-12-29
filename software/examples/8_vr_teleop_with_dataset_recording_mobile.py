#!/usr/bin/env python3
"""
XLerobot 双臂两轮移动底盘 VR 遥操与 LeRobot 数据集采集程序。

这是 ``8_vr_teleop_with_dataset_recording.py`` 的移动底盘版本：

* 记录左、右两侧机械臂的 12 个关节；
* 记录差速底盘的两个通道 ``x.vel`` 与 ``theta.vel``（由左右轮速度换算）；
* 右手柄摇杆控制底盘；
* 不控制、也不记录头部两个电机。

基础脚本通过模块方式加载，原脚本不会被修改。
"""

from __future__ import annotations

import asyncio
import argparse
import importlib.util
import logging
import os
from pathlib import Path
import queue
import shlex
import sys
import threading
import time
import traceback

PROJECT_ROOT = Path(__file__).resolve().parents[2]
SOFTWARE_SRC = PROJECT_ROOT / "software" / "src"
for import_root in (SOFTWARE_SRC, PROJECT_ROOT):
    if str(import_root) not in sys.path:
        sys.path.insert(0, str(import_root))


def _load_base_recording_module():
    """加载基础录制脚本，但不执行它的 main()。"""
    path = Path(__file__).with_name("8_vr_teleop_with_dataset_recording.py")
    spec = importlib.util.spec_from_file_location("_xlerobot_vr_recording_base", path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Could not load the base VR recording script: {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


BASE = _load_base_recording_module()

# 复用基础脚本中已经验证过的硬件、VR、相机和 episode 保存逻辑。
VRMonitor = BASE.VRMonitor
XLerobot2Wheels = BASE.XLerobot2Wheels
XLerobot2WheelsConfig = BASE.XLerobot2WheelsConfig
SO101Kinematics = BASE.SO101Kinematics
SimpleTeleopArm = BASE.SimpleTeleopArm
LEFT_JOINT_MAP = BASE.LEFT_JOINT_MAP
RIGHT_JOINT_MAP = BASE.RIGHT_JOINT_MAP
LeRobotDataset = BASE.LeRobotDataset
ACTION = BASE.ACTION
OBS_STR = BASE.OBS_STR
build_dataset_frame = BASE.build_dataset_frame
hw_to_dataset_features = BASE.hw_to_dataset_features
precise_sleep = BASE.precise_sleep
init_rerun = BASE.init_rerun
log_rerun_data = BASE.log_rerun_data
shutdown_rerun = BASE.shutdown_rerun

ENABLE_LEFT_HAND = True
ENABLE_HEAD = False
BASE_FEATURE_NAMES = ("x.vel", "theta.vel")
DATASET_REPO = BASE.DATASET_REPO
FPS = BASE.FPS
EPISODE_LEN = BASE.EPISODE_LEN
NR_OF_EPISODES = BASE.NR_OF_EPISODES
TASK = BASE.TASK
IMAGE_WRITER_PROCESSES = BASE.IMAGE_WRITER_PROCESSES
IMAGE_WRITER_THREADS = BASE.IMAGE_WRITER_THREADS
DATASET_SHUTDOWN_TIMEOUT_S = BASE.DATASET_SHUTDOWN_TIMEOUT_S
ENABLE_OBSERVATION_RERUN = BASE.ENABLE_OBSERVATION_RERUN
RERUN_COMPRESS_IMAGES = BASE.RERUN_COMPRESS_IMAGES
RERUN_LOG_EVERY_N_FRAMES = BASE.RERUN_LOG_EVERY_N_FRAMES
RERUN_SERVER_IP = BASE.RERUN_SERVER_IP
RERUN_SERVER_PORT = BASE.RERUN_SERVER_PORT
PRINT_EVERY_DATASET_FRAME = BASE.PRINT_EVERY_DATASET_FRAME
MOTOR_READ_MAX_CONSECUTIVE_FAILURES = BASE.MOTOR_READ_MAX_CONSECUTIVE_FAILURES

EARLY_FINISH_EPISODE = BASE.EARLY_FINISH_EPISODE
EARLY_DISCARD_EPISODE = BASE.EARLY_DISCARD_EPISODE
saving_dataset_worker = BASE.saving_dataset_worker
move_arms_to_initial_pose = BASE.move_arms_to_initial_pose
read_camera_observations = BASE.read_camera_observations
sync_read_with_retry = BASE.sync_read_with_retry
safely_disconnect_robot = BASE.safely_disconnect_robot
get_episode_button_decision = BASE.get_episode_button_decision
get_left_episode_control = BASE.get_left_episode_control
get_vr_base_action = BASE.get_vr_base_action
load_original_state = BASE.load_original_state
move_robot_to_original_state = BASE.move_robot_to_original_state

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(name)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)


def mobile_bus_ports(serial_dir=Path("/dev/serial/by-id")):
    """按实验室控制板序列号绑定总线，避免 USB 重连后 ttyACM 编号互换。"""
    left = serial_dir / "usb-1a86_USB_Single_Serial_5B79018582-if00"   # 左臂和头部 7、8
    right = serial_dir / "usb-1a86_USB_Single_Serial_5B8E113983-if00"  # 右臂和底盘 9、10
    if not left.exists() and not right.exists():
        return {}  # 其他机器沿用 XLerobot2WheelsConfig 默认端口
    denied = []
    for name, port in (("左臂和头部", left), ("右臂和底盘", right)):
        if not port.exists():
            raise RuntimeError(f"未找到{name}控制板，请检查 USB 连接：{port}")
        print(f"[BUS] {name} {port.name} -> {port.resolve()}")
        if not os.access(port, os.R_OK | os.W_OK):
            denied.append(port)
    if denied:
        devices = "、".join(str(port.resolve()) for port in denied)
        command = shlex.join(["sudo", "setfacl", "-m", f"u:{os.getuid()}:rw", *map(str, denied)])
        raise PermissionError(f"串口缺少读写权限（{devices}）。请在本机终端执行后重试：\n{command}")
    return {"port1": str(left), "port2": str(right)}


def init_dataset(robot):
    """创建双臂 + 两个差速底盘通道的数据集，不包含头部电机。"""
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
    features.update(hw_to_dataset_features(robot._cameras_ft, OBS_STR))
    dataset = LeRobotDataset.create(
        repo_id=DATASET_REPO,
        root=f"my_dataset_mobile_{time.time()}",
        features=features,
        fps=FPS,
        image_writer_processes=IMAGE_WRITER_PROCESSES,
        image_writer_threads=IMAGE_WRITER_THREADS,
        rgb_encoder=BASE.make_rgb_encoder_config(),
        streaming_encoding=True,
        video_per_episode=True,
    )
    return dataset


def read_base_observation(robot):
    """读取左右轮反馈，并转换为 ``x.vel``/``theta.vel``。"""
    wheel_vel = sync_read_with_retry(robot.bus2, "Present_Velocity", robot.base_motors)
    return robot._wheel_raw_to_body(
        wheel_vel["base_left_wheel"],
        wheel_vel["base_right_wheel"],
    )


class MobileTracking:
    """仅用最新成对的位姿控制机器人，中断后等待双手释放按键、摇杆回中。"""

    def __init__(self, robot, left_arm, right_arm):
        self.robot = robot
        self.arms = (left_arm, right_arm)
        self.stream_id = None
        self.paused = False

    def read(self, pair):
        fresh = pair is not None and time.monotonic() - pair[0] <= 0.25
        if not fresh or pair[1] != self.stream_id:
            if not self.paused:
                self.robot.stop_base()
                for arm in self.arms:
                    if arm is not None:
                        arm.reset_tracking_reference()
                self.paused = True
                print("[VR] 等待双手追踪，请松开按键、让摇杆回中")
            if not fresh:
                return None

        _, stream_id, left, right = pair
        if self.paused:
            for goal in (left, right):
                meta = goal.metadata
                if (meta["grip_active"] or meta["trigger_active"] or any(meta["buttons"].values())
                        or any(abs(v) > BASE.BASE_JOYSTICK_DEADZONE for v in meta["thumbstick"].values())):
                    return None
            self.stream_id = stream_id
            self.paused = False
            print("[VR] 双手追踪已恢复，按住侧握键继续遥操作")
        return {"left": left, "right": right}


def main(argv: list[str] | None = None, *, default_head_camera_mode: str = "rgb", panel=None, manual=False):
    print("XLerobot VR Mobile Recording Example")
    print("=" * 50)

    parser = argparse.ArgumentParser(description="XLeRobot VR 移动底盘双臂数据录制")
    parser.add_argument(
        "--initial-state",
        type=Path,
        default=None,
        help="固定初始姿态 JSON；不指定时使用 XLEROBOT_ORIGINAL_STATE 或修改时间最新文件",
    )
    parser.add_argument(
        "--head-camera-mode",
        choices=("rgb", "depth", "rgbd"),
        default=default_head_camera_mode,
        help="头部 RealSense 输出模式",
    )
    args = parser.parse_args(argv)

    shutdown_event = threading.Event()
    saving_in_progress_event = threading.Event()
    robot = vr_monitor = dataset = dataset_saving_thread = None
    rerun_started = False
    rerun_frame_index = 0
    fixed_positions = None

    try:
        robot_config = XLerobot2WheelsConfig(
            id="my_xlerobot_2wheels_lab",
            include_head_motor_features=False,
            cameras=BASE.xlerobot_2wheels_cameras_config(args.head_camera_mode),
            **mobile_bus_ports(),
        )
        robot = XLerobot2Wheels(robot_config)
        if panel:
            state_path, fixed_positions = load_original_state(args.initial_state)
            robot.connect(restore_only=True)
            panel.preview(robot.cameras)
        else:
            robot.connect()
        print("[MAIN] Successfully connected to robot; head motors are disabled")

        # 即使头部电机不写入数据集，也在录制前恢复其固定角度。
        if fixed_positions is None:
            state_path, fixed_positions = load_original_state(args.initial_state)
        print(f"[POSE] Using original state file: {state_path}")
        move_robot_to_original_state(robot, fixed_positions, duration_s=BASE.ARM_RESET_DURATION_S, fps=FPS)

        vr_monitor = VRMonitor()
        if not vr_monitor.initialize():
            if panel:
                raise RuntimeError("Pico 服务初始化失败")
            print("[MAIN] VR monitor initialization failed")
            return
        vr_thread = threading.Thread(
            target=lambda: asyncio.run(vr_monitor.start_monitoring()),
            daemon=True,
        )
        vr_thread.start()

        obs = robot.get_observation()
        left_arm = SimpleTeleopArm(LEFT_JOINT_MAP, obs, SO101Kinematics(), prefix="left") if ENABLE_LEFT_HAND else None
        right_arm = SimpleTeleopArm(RIGHT_JOINT_MAP, obs, SO101Kinematics(), prefix="right")

        frame_queue = queue.Queue()
        episode_decision_queue = queue.Queue(maxsize=1)
        dataset = None if manual else init_dataset(robot)

        if panel:
            from XLeVR.vr_monitor import get_local_ip
            panel.update("waiting", task=TASK, dataset=None if manual else str(Path(dataset.root).resolve()), fps=FPS,
                         limit=EPISODE_LEN, total=NR_OF_EPISODES, saved=0, frames=0,
                         pico=f"https://{get_local_ip()}:{vr_monitor.config.https_port}")

        if ENABLE_OBSERVATION_RERUN:
            try:
                init_rerun(
                    session_name="xlerobot_vr_mobile_observation",
                    ip=RERUN_SERVER_IP,
                    port=RERUN_SERVER_PORT,
                )
                rerun_started = True
            except Exception as exc:
                logger.warning("Rerun initialization failed; recording continues: %s", exc)

        if not manual:
            dataset_saving_thread = threading.Thread(
                target=saving_dataset_worker,
                args=(dataset, frame_queue, episode_decision_queue, shutdown_event, saving_in_progress_event),
                kwargs={"upload_on_completion": panel is None},
                daemon=True,
            )
            dataset_saving_thread.start()

        episode_frame_nr = 0
        confirmation_buttons_released = False
        confirmation_prompt_shown = False
        episode_reset_done = False
        left_episode_buttons_released = True
        camera_read_states = {}
        consecutive_motor_read_failures = 0

        tracking = MobileTracking(robot, left_arm, right_arm)
        while not shutdown_event.is_set():
            if panel and (not vr_thread.is_alive() or (
                getattr(vr_monitor, "is_running", False) and not vr_monitor.vr_server.is_running
            )):
                raise RuntimeError("Pico 服务已停止，请检查 8442 和 8443 端口及证书")
            if saving_in_progress_event.is_set():
                if not episode_reset_done:
                    if panel:
                        panel.update("resetting")
                    # 进入确认阶段立即停止底盘，并将双臂和头部恢复到 JSON 固定姿态。
                    robot.stop_base()
                    move_robot_to_original_state(
                        robot,
                        fixed_positions,
                        duration_s=BASE.ARM_RESET_DURATION_S,
                        fps=FPS,
                    )
                    left_arm.restore_initial_target()
                    right_arm.restore_initial_target()
                    episode_reset_done = True
                if not confirmation_prompt_shown:
                    print("[EPISODE] Arms/head reset and base stopped. Right A = keep, Right B = discard")
                    confirmation_prompt_shown = True
                # 复位需要数秒，必须读取复位后的新按键。
                dual_goals = tracking.read(vr_monitor.vr_server.latest_pair)
                decision = None
                if panel:
                    panel.update("review", tracked=dual_goals is not None)
                    decision = panel.command()
                if decision not in ("keep", "discard"):
                    button = get_episode_button_decision(dual_goals)
                    if dual_goals is None:
                        confirmation_buttons_released = False
                    elif button is None:
                        confirmation_buttons_released = True
                    elif confirmation_buttons_released:
                        decision = button
                if decision in ("keep", "discard"):
                    if panel:
                        panel.update("saving")
                    episode_decision_queue.put(decision)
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

            episode_reset_done = False
            start_loop_t = time.perf_counter()
            dual_goals = tracking.read(vr_monitor.vr_server.latest_pair)
            if manual:
                panel.update("manual" if dual_goals else "waiting", tracked=dual_goals is not None)
            elif panel:
                phase = "recording" if dual_goals else ("paused" if episode_frame_nr else "waiting")
                panel.update(phase, frames=episode_frame_nr, tracked=dual_goals is not None,
                             saved=dataset.meta.total_episodes)
                if panel.command() == "finish" and episode_frame_nr:
                    panel.update("resetting", frames=episode_frame_nr)
                    episode_frame_nr = 0
                    saving_in_progress_event.set()
                    frame_queue.put(EARLY_FINISH_EPISODE)
                    continue
            if dual_goals is None:
                time.sleep(0.01)
                continue
            left_goal = dual_goals.get("left")
            right_goal = dual_goals.get("right")

            left_episode_control = None if manual else get_left_episode_control(dual_goals)
            if left_episode_control is None:
                left_episode_buttons_released = True
            elif left_episode_buttons_released:
                left_episode_buttons_released = False
                if panel:
                    if not episode_frame_nr:
                        continue
                    panel.update("resetting", frames=episode_frame_nr)
                episode_frame_nr = 0
                saving_in_progress_event.set()
                if left_episode_control == "early_finish":
                    frame_queue.put(EARLY_FINISH_EPISODE)
                    continue
                frame_queue.put(EARLY_DISCARD_EPISODE)
                robot.stop_base()
                move_robot_to_original_state(
                    robot,
                    fixed_positions,
                    duration_s=BASE.ARM_RESET_DURATION_S,
                    fps=FPS,
                )
                if left_arm is not None:
                    left_arm.restore_initial_target()
                    left_arm.reset_tracking_reference()
                right_arm.restore_initial_target()
                right_arm.reset_tracking_reference()
                while saving_in_progress_event.is_set() and not shutdown_event.is_set():
                    time.sleep(0.02)
                continue

            if left_arm is not None:
                left_arm.handle_vr_input(left_goal, gripper_state=None)
            right_arm.handle_vr_input(right_goal, gripper_state=None)

            try:
                left_action, left_obs = left_arm.p_control_action(robot) if left_arm is not None else ({}, {})
                right_action, right_obs = right_arm.p_control_action(robot)
                base_action = get_vr_base_action(right_goal, robot, speed_goal=left_goal)
                if not base_action:
                    base_action = dict.fromkeys(BASE_FEATURE_NAMES, 0.0)
                base_obs = read_base_observation(robot)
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
            action = {**left_action, **right_action, **base_action}
            robot.send_action(action)
            if manual:
                precise_sleep(1 / FPS - (time.perf_counter() - start_loop_t))
                continue

            camera_obs, missing_cameras = read_camera_observations(robot.cameras, camera_read_states)
            if missing_cameras:
                precise_sleep(1 / FPS - (time.perf_counter() - start_loop_t))
                continue

            action_features = {**left_action, **right_action, **base_action}
            obs_features = {**left_obs, **right_obs, **base_obs, **camera_obs}
            action_frame = build_dataset_frame(dataset.features, action_features, prefix=ACTION)
            observation_frame = build_dataset_frame(dataset.features, obs_features, prefix=OBS_STR)
            frame_queue.put({**observation_frame, **action_frame, "task": TASK})
            episode_frame_nr += 1
            if episode_frame_nr >= EPISODE_LEN:
                if panel:
                    panel.update("resetting", frames=episode_frame_nr)
                episode_frame_nr = 0
                saving_in_progress_event.set()

            if rerun_started and rerun_frame_index % RERUN_LOG_EVERY_N_FRAMES == 0:
                try:
                    log_rerun_data(observation=obs_features, action=None, compress_images=RERUN_COMPRESS_IMAGES)
                except Exception as exc:
                    logger.warning("Rerun logging stopped; recording continues: %s", exc)
                    rerun_started = False
            rerun_frame_index += 1
            precise_sleep(1 / FPS - (time.perf_counter() - start_loop_t))

        if panel and not manual and dataset.meta.total_episodes < NR_OF_EPISODES:
            raise RuntimeError("录制线程异常停止，请查看运行日志")
    except KeyboardInterrupt:
        print("\n[MAIN] Ctrl+C received; stopping and discarding the unconfirmed episode...")
    except Exception:
        if panel:
            raise
        traceback.print_exc()
    finally:
        shutdown_event.set()
        if robot is not None:
            try:
                robot.stop_base()
            except Exception as exc:
                logger.warning("Failed to stop mobile base during shutdown: %s", exc)
        if dataset_saving_thread and dataset_saving_thread.is_alive():
            dataset_saving_thread.join(timeout=None if panel else DATASET_SHUTDOWN_TIMEOUT_S)
        # 只有完成全部计划 episode 才在断开前恢复固定姿态；Ctrl+C/异常退出不再移动机械臂。
        completed_episodes = getattr(getattr(dataset, "meta", None), "total_episodes", 0)
        if panel:
            panel.close()
            panel.update("stopping", saved=completed_episodes)
        if not panel and robot is not None and fixed_positions is not None and completed_episodes >= NR_OF_EPISODES:
            try:
                move_robot_to_original_state(
                    robot,
                    fixed_positions,
                    duration_s=BASE.ARM_RESET_DURATION_S,
                    fps=FPS,
                )
            except Exception as exc:
                logger.warning("Failed to restore final fixed pose: %s", exc)
        safely_disconnect_robot(robot)
        if rerun_started:
            try:
                import rerun as rr
                rr.disconnect()
                shutdown_rerun()
            except Exception as exc:
                logger.warning("Rerun shutdown failed: %s", exc)


if __name__ == "__main__":
    main()
