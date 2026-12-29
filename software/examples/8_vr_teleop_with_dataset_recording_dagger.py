#!/usr/bin/env python3
"""
XLerobot VR DAgger (Recovery and Correction) data collection.

This entry point keeps the proven VR control, camera timeout handling and safe
shutdown code from ``8_vr_teleop_with_dataset_recording.py``, while adding the
three-phase LeRobot DAgger state machine:

    PAUSED <-> AUTONOMOUS      right A
    PAUSED <-> CORRECTING      right B

Other controls:

    left X   approve/save the current episode, remain PAUSED
    left Y   discard the current episode, remain PAUSED
    Ctrl+C   stop and discard the current unsaved episode

The process always starts PAUSED.  In corrections-only mode (the default),
each explicitly completed correction window is one episode.  With
``--record-autonomous``, autonomous and correction frames are both recorded
and tagged with the boolean ``intervention`` feature.

Example (run in the environment that owns /home/dong/my_ws/lerobot)::

    /home/dong/miniforge3/envs/xlerobot_v312/bin/python \
      software/examples/8_vr_teleop_with_dataset_recording_dagger.py \
      --policy-path /home/dong/my_ws/lerobot/outputs/train/my_dataset_0902_no_head_96x128/dp_xlerobot_ac_40_exec_30_drop_00/checkpoints/050000/pretrained_model \
      --dataset-repo dongdong123123/rollout_xlerobot_dagger \
      --task "Place the toothpaste and toothbrush into the cup, then move the cup to the designated location."
"""

from __future__ import annotations

import argparse
import asyncio
from dataclasses import dataclass, field
from datetime import datetime
import importlib.util
import logging
from pathlib import Path
import queue
import sys
import threading
import time
import traceback
from types import ModuleType
from typing import Any

import cv2
import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[2]
SOFTWARE_SRC = PROJECT_ROOT / "software" / "src"
for import_root in (SOFTWARE_SRC, PROJECT_ROOT):
    if str(import_root) not in sys.path:
        sys.path.insert(0, str(import_root))


def _load_base_recording_module() -> ModuleType:
    """Load the existing numbered example without executing its ``main()``."""
    path = Path(__file__).with_name("8_vr_teleop_with_dataset_recording.py")
    spec = importlib.util.spec_from_file_location("_xlerobot_vr_recording_base", path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Could not load the base VR recording script: {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


BASE = _load_base_recording_module()

# Hardware-specific code stays in the existing example, which is already tuned
# for this robot.  Loading it as a module does not execute its guarded main().
VRMonitor = BASE.VRMonitor
XLerobot2Wheels = BASE.XLerobot2Wheels
XLerobot2WheelsConfig = BASE.XLerobot2WheelsConfig
SO101Kinematics = BASE.SO101Kinematics
SimpleTeleopArm = BASE.SimpleTeleopArm
SimpleHeadControl = BASE.SimpleHeadControl
LEFT_JOINT_MAP = BASE.LEFT_JOINT_MAP
RIGHT_JOINT_MAP = BASE.RIGHT_JOINT_MAP
HEAD_MOTOR_MAP = BASE.HEAD_MOTOR_MAP
move_arms_to_initial_pose = BASE.move_arms_to_initial_pose
read_camera_observations = BASE.read_camera_observations
safely_disconnect_robot = BASE.safely_disconnect_robot
load_original_state = BASE.load_original_state
move_robot_to_original_state = BASE.move_robot_to_original_state

from lerobot.configs import FeatureType  # noqa: E402
from lerobot.configs.policies import PreTrainedConfig  # noqa: E402
from lerobot.datasets.lerobot_dataset import LeRobotDataset  # noqa: E402
from lerobot.policies import get_policy_class, make_pre_post_processors  # noqa: E402
from lerobot.rollout.inference.sync import SyncInferenceEngine  # noqa: E402
from lerobot.rollout.strategies.dagger import DAggerEvents, DAggerPhase  # noqa: E402
from lerobot.utils.constants import ACTION, OBS_STR  # noqa: E402
from lerobot.utils.feature_utils import build_dataset_frame  # noqa: E402
from lerobot.utils.robot_utils import precise_sleep  # noqa: E402


logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(name)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)


class _RuntimeNoiseFilter(logging.Filter):
    """Hide known high-frequency warnings that do not require operator action."""

    _SUPPRESSED_PREFIXES = (
        "Relative goal position magnitude had to be clamped to be safe.",
        "Control loop is slower than target:",
    )

    def filter(self, record: logging.LogRecord) -> bool:
        message = record.getMessage()
        return not any(message.startswith(prefix) for prefix in self._SUPPRESSED_PREFIXES)


for _handler in logging.getLogger().handlers:
    _handler.addFilter(_RuntimeNoiseFilter())

DEFAULT_TASK = BASE.TASK
DEFAULT_NUM_EPISODES = 50
DEFAULT_EPISODE_TIME_S = 60.0
DEFAULT_ENVIRONMENT_RESET_TIME_S = BASE.RESET_LEN / BASE.FPS
DEFAULT_VR_STALE_TIMEOUT_S = 1.0
DEFAULT_MAX_RELATIVE_TARGET = 10.0
DATASET_SHUTDOWN_TIMEOUT_S = BASE.DATASET_SHUTDOWN_TIMEOUT_S
BASE_FEATURE_NAMES = ("x.vel", "theta.vel")


@dataclass(frozen=True)
class PolicySchema:
    state_dim: int
    action_dim: int
    # Raw camera key -> HWC dataset shape.
    image_shapes: dict[str, tuple[int, int, int]]


@dataclass
class PolicyRuntime:
    config: PreTrainedConfig
    engine: SyncInferenceEngine
    device: str


@dataclass(frozen=True)
class VRSignals:
    pause_resume: bool = False
    correction: bool = False
    finish_episode: bool = False
    discard: bool = False


class VRDAggerControls:
    """Convert VR face buttons into debounced, rising-edge DAgger signals."""

    def __init__(self) -> None:
        self._previous = {
            "right_a": False,
            "right_b": False,
            "left_x": False,
            "left_y": False,
        }

    @staticmethod
    def _button(goal: Any, name: str) -> bool:
        metadata = getattr(goal, "metadata", None) or {}
        buttons = metadata.get("buttons", {}) or {}
        return bool(buttons.get(name, False))

    def poll(self, dual_goals: dict[str, Any] | None) -> VRSignals:
        if not dual_goals:
            # A missing packet is not treated as a release.  This prevents a
            # held button from firing again after a short connection dropout.
            return VRSignals()

        left = dual_goals.get("left")
        right = dual_goals.get("right")
        current = {
            "right_a": self._button(right, "a"),
            "right_b": self._button(right, "b"),
            # WebXR normalizes the physical left X/Y buttons to a/b.
            "left_x": self._button(left, "a"),
            "left_y": self._button(left, "b"),
        }
        rising = {name: value and not self._previous[name] for name, value in current.items()}
        self._previous = current
        return VRSignals(
            pause_resume=rising["right_a"],
            correction=rising["right_b"],
            finish_episode=rising["left_x"],
            discard=rising["left_y"],
        )


@dataclass
class DatasetCommand:
    kind: str
    payload: dict[str, Any] | None = None
    ack: threading.Event | None = None


@dataclass
class DatasetWorkerStatus:
    saved_episodes: int = 0
    error: BaseException | None = None
    finalized: threading.Event = field(default_factory=threading.Event)


def _positive_int(value: str) -> int:
    parsed = int(value)
    if parsed <= 0:
        raise argparse.ArgumentTypeError("must be greater than zero")
    return parsed


def _positive_float(value: str) -> float:
    parsed = float(value)
    if parsed <= 0:
        raise argparse.ArgumentTypeError("must be greater than zero")
    return parsed


def _non_negative_float(value: str) -> float:
    parsed = float(value)
    if parsed < 0:
        raise argparse.ArgumentTypeError("must be zero or greater")
    return parsed


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="XLeRobot VR DAgger dataset recording")
    parser.add_argument("--policy-path", required=True, help="Local checkpoint path or Hub policy ID")
    parser.add_argument(
        "--dataset-repo",
        required=True,
        help="Local dataset repo ID; a timestamp is appended, but nothing is uploaded",
    )
    parser.add_argument("--dataset-root", type=Path, default=None, help="Absolute or project-relative local root")
    parser.add_argument("--task", default=DEFAULT_TASK)
    parser.add_argument("--device", default=None, help="Inference device; defaults to the checkpoint config")
    parser.add_argument("--record-autonomous", action="store_true", help="Record autonomous and correction frames")
    parser.add_argument("--num-episodes", type=_positive_int, default=DEFAULT_NUM_EPISODES)
    parser.add_argument("--episode-time-s", type=_positive_float, default=DEFAULT_EPISODE_TIME_S)
    parser.add_argument(
        "--environment-reset-time-s",
        type=_non_negative_float,
        default=DEFAULT_ENVIRONMENT_RESET_TIME_S,
        help="Manual environment reset window after left X (default: 5 seconds)",
    )
    parser.add_argument("--fps", type=_positive_int, default=30)
    parser.add_argument("--enable-head", action="store_true", help="Expose and control the two head joints")
    parser.add_argument(
        "--enable-mobile",
        action="store_true",
        help="Expose and control the differential-drive x.vel and theta.vel features",
    )
    parser.add_argument("--robot-id", default="my_xlerobot_2wheels_lab")
    parser.add_argument("--port1", default="/dev/ttyACM0")
    parser.add_argument("--port2", default="/dev/ttyACM1")
    parser.add_argument(
        "--initial-state",
        type=Path,
        default=None,
        help="固定初始姿态 JSON；不指定时使用 XLEROBOT_ORIGINAL_STATE 或修改时间最新文件",
    )
    parser.add_argument(
        "--max-relative-target",
        type=_positive_float,
        default=DEFAULT_MAX_RELATIVE_TARGET,
        help="Maximum per-command joint displacement in normalized motor units",
    )
    parser.add_argument("--vr-stale-timeout-s", type=_positive_float, default=DEFAULT_VR_STALE_TIMEOUT_S)
    parser.add_argument("--display-data", action="store_true", help="Display recorded observations in Rerun")
    parser.add_argument("--rerun-ip", default=BASE.RERUN_SERVER_IP)
    parser.add_argument("--rerun-port", type=int, default=BASE.RERUN_SERVER_PORT)
    return parser.parse_args(argv)


def recorded_feature_names(enable_head: bool, enable_mobile: bool = False) -> list[str]:
    names = [f"{motor}.pos" for motor in LEFT_JOINT_MAP.values()]
    names.extend(f"{motor}.pos" for motor in RIGHT_JOINT_MAP.values())
    if enable_head:
        names.extend(f"{motor}.pos" for motor in HEAD_MOTOR_MAP.values())
    if enable_mobile:
        names.extend(BASE_FEATURE_NAMES)
    return names


def inspect_policy_schema(policy_config: PreTrainedConfig, expected_joint_dim: int) -> PolicySchema:
    """Fail before hardware connection when policy and XLeRobot features differ."""
    input_features = policy_config.input_features or {}
    output_features = policy_config.output_features or {}

    state_feature = input_features.get(f"{OBS_STR}.state")
    if state_feature is None or state_feature.type is not FeatureType.STATE:
        raise ValueError("Policy must define an observation.state STATE feature")
    state_shape = tuple(state_feature.shape)
    if state_shape != (expected_joint_dim,):
        raise ValueError(
            f"Policy state shape {state_shape} does not match the configured "
            f"XLeRobot joint dimension ({expected_joint_dim},)"
        )

    action_feature = output_features.get(ACTION)
    if action_feature is None or action_feature.type is not FeatureType.ACTION:
        raise ValueError("Policy must define an action ACTION feature")
    action_shape = tuple(action_feature.shape)
    if action_shape != (expected_joint_dim,):
        raise ValueError(
            f"Policy action shape {action_shape} does not match the configured "
            f"XLeRobot joint dimension ({expected_joint_dim},)"
        )

    image_shapes: dict[str, tuple[int, int, int]] = {}
    for feature_name, feature in input_features.items():
        if feature.type is not FeatureType.VISUAL:
            continue
        prefix = f"{OBS_STR}.images."
        if not feature_name.startswith(prefix):
            raise ValueError(f"Unsupported visual feature name: {feature_name}")
        chw = tuple(feature.shape)
        if len(chw) != 3 or chw[0] not in (1, 3):
            raise ValueError(f"Policy visual feature {feature_name} must have CHW shape, got {chw}")
        channels, height, width = chw
        image_shapes[feature_name.removeprefix(prefix)] = (height, width, channels)

    required_cameras = {"left_wrist", "right_wrist", "head"}
    if set(image_shapes) != required_cameras:
        raise ValueError(
            "Policy camera features must exactly match "
            f"{sorted(required_cameras)}; got {sorted(image_shapes)}"
        )

    return PolicySchema(
        state_dim=expected_joint_dim,
        action_dim=expected_joint_dim,
        image_shapes=image_shapes,
    )


def make_dataset_features(joint_names: list[str], schema: PolicySchema) -> dict[str, dict[str, Any]]:
    features: dict[str, dict[str, Any]] = {
        ACTION: {
            "dtype": "float32",
            "shape": (len(joint_names),),
            "names": joint_names,
        },
        f"{OBS_STR}.state": {
            "dtype": "float32",
            "shape": (len(joint_names),),
            "names": joint_names,
        },
        "intervention": {
            "dtype": "bool",
            "shape": (1,),
            "names": None,
        },
    }
    for camera_name, shape in schema.image_shapes.items():
        features[f"{OBS_STR}.images.{camera_name}"] = {
            "dtype": "video",
            "shape": shape,
            "names": ["height", "width", "channels"],
            "info": {"is_depth_map": shape[2] == 1},
        }
    return features


def load_policy_runtime(
    args: argparse.Namespace,
    policy_config: PreTrainedConfig,
    dataset_features: dict[str, dict[str, Any]],
    joint_names: list[str],
) -> PolicyRuntime:
    if args.device is not None:
        policy_config.device = args.device
    device = str(policy_config.device or "cpu")
    policy_config.pretrained_path = Path(args.policy_path)

    if getattr(policy_config, "use_peft", False):
        raise NotImplementedError("PEFT checkpoints are not supported by this standalone DAgger script")

    logger.info("Loading %s policy on %s", policy_config.type, device)
    policy_class = get_policy_class(policy_config.type)
    policy = policy_class.from_pretrained(args.policy_path, config=policy_config)
    policy = policy.to(device)
    policy.eval()

    preprocessor, postprocessor = make_pre_post_processors(
        policy_cfg=policy_config,
        pretrained_path=args.policy_path,
        preprocessor_overrides={"device_processor": {"device": device}},
    )
    engine = SyncInferenceEngine(
        policy=policy,
        preprocessor=preprocessor,
        postprocessor=postprocessor,
        dataset_features=dataset_features,
        ordered_action_keys=joint_names,
        task=args.task,
        device=device,
        robot_type=XLerobot2Wheels.name,
    )
    return PolicyRuntime(config=policy_config, engine=engine, device=device)


def create_dataset(
    args: argparse.Namespace,
    repo_id: str,
    root: Path,
    features: dict[str, dict[str, Any]],
) -> LeRobotDataset:
    root.parent.mkdir(parents=True, exist_ok=True)
    return LeRobotDataset.create(
        repo_id=repo_id,
        fps=args.fps,
        root=root,
        robot_type=XLerobot2Wheels.name,
        features=features,
        use_videos=True,
        image_writer_processes=BASE.IMAGE_WRITER_PROCESSES,
        image_writer_threads=BASE.IMAGE_WRITER_THREADS,
        batch_encoding_size=1,
        rgb_encoder=BASE.make_rgb_encoder_config(),
        streaming_encoding=True,
        video_per_episode=True,
    )


def dataset_worker(
    dataset: LeRobotDataset,
    commands: queue.Queue[DatasetCommand],
    status: DatasetWorkerStatus,
) -> None:
    """Own all local dataset mutations so command ordering is deterministic."""
    try:
        running = True
        while running:
            command = commands.get()
            try:
                if command.kind == "frame":
                    if command.payload is None:
                        raise ValueError("frame command has no payload")
                    dataset.add_frame(command.payload)

                elif command.kind == "save":
                    if dataset.has_pending_frames():
                        dataset.save_episode()
                        status.saved_episodes += 1
                        logger.info("Saved DAgger episode %d", dataset.num_episodes - 1)
                    else:
                        logger.warning("Ignoring save request because the episode has no frames")

                elif command.kind == "discard":
                    if dataset.has_pending_frames():
                        dataset.clear_episode_buffer(delete_images=True)
                        logger.info("Discarded the current unsaved episode")
                    else:
                        logger.info("Discard requested with no pending dataset frames")

                elif command.kind == "stop":
                    # Ctrl+C and all failure paths deliberately discard partial data.
                    if dataset.has_pending_frames():
                        dataset.clear_episode_buffer(delete_images=True)
                        logger.info("Discarded the unfinished episode during shutdown")
                    running = False

                else:
                    raise ValueError(f"Unknown dataset command: {command.kind}")
            finally:
                if command.ack is not None:
                    command.ack.set()
                commands.task_done()

    except BaseException as exc:
        status.error = exc
        logger.error("Dataset worker failed: %s", exc, exc_info=True)
    finally:
        try:
            if dataset.has_pending_frames():
                dataset.clear_episode_buffer(delete_images=True)
            dataset.finalize()
        except BaseException as exc:
            if status.error is None:
                status.error = exc
            logger.error("Dataset finalization failed: %s", exc, exc_info=True)
        status.finalized.set()


def read_state_observation(
    robot: Any,
    enable_head: bool,
    enable_mobile: bool = False,
) -> dict[str, float]:
    left = robot.bus1.sync_read("Present_Position", robot.left_arm_motors)
    right = robot.bus2.sync_read("Present_Position", robot.right_arm_motors)
    observation = {f"{name}.pos": value for name, value in left.items()}
    observation.update({f"{name}.pos": value for name, value in right.items()})
    if enable_head:
        head = robot.bus1.sync_read("Present_Position", robot.head_motors)
        observation.update({f"{name}.pos": value for name, value in head.items()})
    if enable_mobile:
        observation.update(read_base_observation(robot))
    return observation


def read_base_observation(robot: Any) -> dict[str, float]:
    """Read wheel feedback and expose the two policy-level mobile features."""
    wheel_velocity = robot.bus2.sync_read("Present_Velocity", robot.base_motors)
    return robot._wheel_raw_to_body(
        wheel_velocity["base_left_wheel"],
        wheel_velocity["base_right_wheel"],
    )


def sync_teleop_targets_to_observation(
    observation: dict[str, float],
    left_arm: SimpleTeleopArm,
    right_arm: SimpleTeleopArm,
    head_control: SimpleHeadControl | None,
) -> None:
    """Anchor delta teleoperation at the follower's current policy pose."""
    for arm in (left_arm, right_arm):
        target = {
            joint: float(observation[f"{motor}.pos"])
            for joint, motor in arm.joint_map.items()
        }
        arm.joint_positions = target.copy()
        arm.target_positions = target
        arm._sync_kinematic_state_to_target()
        arm.reset_tracking_reference()

    if head_control is not None:
        head_control.target_positions = {
            motor: float(observation[f"{motor}.pos"])
            for motor in HEAD_MOTOR_MAP.values()
        }
        head_control.last_update_time = time.monotonic()


def resize_camera_observations(
    camera_observation: dict[str, np.ndarray],
    image_shapes: dict[str, tuple[int, int, int]],
) -> dict[str, np.ndarray]:
    resized: dict[str, np.ndarray] = {}
    for camera_name, (height, width, channels) in image_shapes.items():
        if camera_name not in camera_observation:
            raise KeyError(f"Camera observation is missing '{camera_name}'")
        image = np.asarray(camera_observation[camera_name])
        if image.ndim != 3 or image.shape[2] != channels:
            raise ValueError(
                f"Camera {camera_name} produced shape {image.shape}; expected HWC with {channels} channels"
            )
        if image.shape[:2] != (height, width):
            interpolation = (
                cv2.INTER_AREA
                if image.shape[0] >= height and image.shape[1] >= width
                else cv2.INTER_LINEAR
            )
            image = cv2.resize(image, (width, height), interpolation=interpolation)
        resized[camera_name] = np.ascontiguousarray(image).copy()
    return resized


def build_lerobot_frame(
    features: dict[str, dict[str, Any]],
    observation: dict[str, Any],
    action: dict[str, Any],
    task: str,
    intervention: bool,
) -> dict[str, Any]:
    observation_frame = build_dataset_frame(features, observation, prefix=OBS_STR)
    action_frame = build_dataset_frame(features, action, prefix=ACTION)
    return {
        **observation_frame,
        **action_frame,
        "task": task,
        "intervention": np.array([intervention], dtype=bool),
    }


def infer_policy_action(
    runtime: PolicyRuntime,
    features: dict[str, dict[str, Any]],
    observation: dict[str, Any],
    joint_names: list[str],
) -> dict[str, float]:
    observation_frame = build_dataset_frame(features, observation, prefix=OBS_STR)
    action_tensor = runtime.engine.get_action(observation_frame)
    if action_tensor is None:
        raise RuntimeError("Synchronous inference returned no action")
    if len(action_tensor) != len(joint_names):
        raise ValueError(
            f"Policy returned {len(action_tensor)} actions, expected {len(joint_names)}"
        )
    return {name: float(action_tensor[index].item()) for index, name in enumerate(joint_names)}


def _wait_for_ack(ack: threading.Event, status: DatasetWorkerStatus) -> None:
    while not ack.wait(timeout=0.1):
        if status.error is not None:
            raise RuntimeError("Dataset worker failed") from status.error
    if status.error is not None:
        raise RuntimeError("Dataset worker failed") from status.error


def _sleep_remaining(loop_started_at: float, fps: int) -> None:
    remaining = 1.0 / fps - (time.perf_counter() - loop_started_at)
    if remaining > 0:
        precise_sleep(remaining)


def wait_for_environment_reset(duration_s: float) -> None:
    """Keep control paused while the operator restores the physical scene."""
    if duration_s <= 0:
        logger.info("Environment reset window skipped (--environment-reset-time-s=0)")
        return

    logger.info("Environment reset window started (%.1f seconds)", duration_s)
    deadline = time.monotonic() + duration_s
    last_reported_second: int | None = None
    while True:
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            break
        reported_second = int(remaining + 0.999)
        if reported_second != last_reported_second:
            print(f"[ENV RESET] {reported_second}s remaining...")
            last_reported_second = reported_second
        precise_sleep(min(0.1, remaining))
    logger.info("Environment reset window complete; phase remains PAUSED")


def run(args: argparse.Namespace) -> int:
    if not args.task.strip():
        raise ValueError("--task must not be empty")

    # The current base helpers use their module-level FPS for smooth reset.
    BASE.FPS = args.fps
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    stamped_repo_id = f"{args.dataset_repo}_{timestamp}"
    dataset_root = args.dataset_root or PROJECT_ROOT / "XLeVR" / f"my_dataset_dagger_{timestamp}"
    if not dataset_root.is_absolute():
        dataset_root = (PROJECT_ROOT / dataset_root).resolve()

    action_names = recorded_feature_names(args.enable_head, args.enable_mobile)
    logger.info("Reading policy configuration before connecting hardware")
    policy_config = PreTrainedConfig.from_pretrained(args.policy_path)
    schema = inspect_policy_schema(policy_config, len(action_names))
    features = make_dataset_features(action_names, schema)
    policy_runtime = load_policy_runtime(args, policy_config, features, action_names)

    logger.info("DAgger dataset repo: %s", stamped_repo_id)
    logger.info("DAgger dataset root: %s", dataset_root)
    logger.info(
        "Recording mode: %s",
        "autonomous + corrections" if args.record_autonomous else "corrections only",
    )
    logger.info(
        "Policy controls: arms%s%s (%d dimensions)",
        " + head" if args.enable_head else "",
        " + mobile base" if args.enable_mobile else "",
        len(action_names),
    )

    robot = None
    left_arm = None
    right_arm = None
    head_control = None
    vr_monitor = None
    vr_thread: threading.Thread | None = None
    dataset = None
    worker_thread: threading.Thread | None = None
    command_queue: queue.Queue[DatasetCommand] = queue.Queue()
    worker_status = DatasetWorkerStatus()
    rerun_started = False
    engine_started = False
    exit_code = 0

    try:
        robot_config = XLerobot2WheelsConfig(
            id=args.robot_id,
            port1=args.port1,
            port2=args.port2,
            use_degrees=False,
            include_head_motor_features=args.enable_head,
            max_relative_target=args.max_relative_target,
        )
        robot = XLerobot2Wheels(robot_config)
        robot.connect()
        logger.info("Robot connected and calibrated")

        if args.enable_mobile:
            robot.stop_base()
            logger.info("Mobile base enabled; commanded zero velocity before startup reset")

        # 录制前先恢复双臂和头部的固定姿态；头部是否纳入策略特征不影响恢复。
        state_path, fixed_positions = load_original_state(args.initial_state)
        logger.info("Using original state file: %s", state_path)
        move_robot_to_original_state(robot, fixed_positions, duration_s=BASE.ARM_RESET_DURATION_S, fps=args.fps)

        initial_observation = read_state_observation(robot, args.enable_head, args.enable_mobile)
        left_arm = SimpleTeleopArm(LEFT_JOINT_MAP, initial_observation, SO101Kinematics(), prefix="left")
        right_arm = SimpleTeleopArm(RIGHT_JOINT_MAP, initial_observation, SO101Kinematics(), prefix="right")
        head_control = SimpleHeadControl(initial_observation) if args.enable_head else None

        vr_monitor = VRMonitor()
        if not vr_monitor.initialize():
            raise RuntimeError("VR monitor initialization failed")
        vr_thread = threading.Thread(
            target=lambda: asyncio.run(vr_monitor.start_monitoring()),
            daemon=True,
            name="xlerobot-vr-monitor",
        )
        vr_thread.start()
        logger.info("VR monitor started")

        dataset = create_dataset(args, stamped_repo_id, dataset_root, features)
        worker_thread = threading.Thread(
            target=dataset_worker,
            args=(dataset, command_queue, worker_status),
            daemon=True,
            name="xlerobot-dagger-dataset",
        )
        worker_thread.start()

        if args.display_data:
            try:
                BASE.init_rerun(
                    session_name="xlerobot_vr_dagger",
                    ip=args.rerun_ip,
                    port=args.rerun_port,
                )
                rerun_started = True
            except Exception as exc:
                logger.warning("Rerun initialization failed; recording continues: %s", exc)

        engine = policy_runtime.engine
        engine.start()
        engine_started = True
        engine.reset()
        engine.pause()

        dagger_events = DAggerEvents()
        dagger_events.reset()
        dagger_events.phase = DAggerPhase.PAUSED
        vr_controls = VRDAggerControls()

        episode_frame_limit = max(1, round(args.episode_time_s * args.fps))
        current_episode_frames = 0
        episode_pending_review = False
        requested_saves = 0
        correction_open = False
        rotation_pending = False
        camera_read_states: dict[str, dict[str, Any]] = {}
        last_vr_packet_at: float | None = None
        previous_vr_goals: tuple[Any, Any] = (None, None)
        vr_stale_reported = False
        rerun_frame_index = 0

        print(
            "\n========== VR DAgger 按键 ==========\n"
            "右手 A：暂停 / 继续自主运行\n"
            "右手 B：开始 / 结束 episode 录制\n"
            "左手 X：通过并保存待审核 episode\n"
            "左手 Y：丢弃待审核 episode\n"
            "Ctrl+C：停止程序并丢弃未保存数据\n"
            "当前状态：已暂停\n"
            "===================================",
            flush=True,
        )

        def log_observation_to_rerun(observation: dict[str, Any]) -> None:
            nonlocal rerun_started, rerun_frame_index
            if not rerun_started:
                return
            if rerun_frame_index % BASE.RERUN_LOG_EVERY_N_FRAMES == 0:
                try:
                    BASE.log_rerun_data(
                        observation=observation,
                        action=None,
                        compress_images=BASE.RERUN_COMPRESS_IMAGES,
                    )
                except Exception as exc:
                    logger.warning("Rerun logging stopped; recording is unaffected: %s", exc)
                    rerun_started = False
            rerun_frame_index += 1

        def request_save(reason: str, *, wait: bool = False) -> bool:
            nonlocal current_episode_frames, requested_saves, rotation_pending
            if current_episode_frames <= 0:
                logger.info("No frames to save for %s", reason)
                return False
            ack = threading.Event() if wait else None
            command_queue.put(DatasetCommand("save", ack=ack))
            requested_saves += 1
            logger.info(
                "Queued episode %d for saving (%s, %d frames)",
                requested_saves - 1,
                reason,
                current_episode_frames,
            )
            current_episode_frames = 0
            rotation_pending = False
            if ack is not None:
                _wait_for_ack(ack, worker_status)
            return True

        def discard_episode() -> None:
            nonlocal current_episode_frames, correction_open, rotation_pending, episode_pending_review
            if not episode_pending_review or current_episode_frames <= 0:
                logger.info("Left Y ignored: no episode is pending review")
                print("[按键] 左手 Y：当前没有待审核的 episode", flush=True)
                return

            dagger_events.phase = DAggerPhase.PAUSED
            engine.pause()
            if args.enable_mobile:
                robot.stop_base()
            ack = threading.Event()
            command_queue.put(DatasetCommand("discard", ack=ack))
            _wait_for_ack(ack, worker_status)

            current_episode_frames = 0
            correction_open = False
            rotation_pending = False
            episode_pending_review = False
            logger.info(
                "Current episode discarded; episode index remains %d. Phase is PAUSED.",
                requested_saves,
            )
            print("[按键] 左手 Y：当前 episode 已丢弃；保持暂停，不复位", flush=True)

        def approve_episode() -> bool:
            nonlocal correction_open, rotation_pending, episode_pending_review
            if not episode_pending_review or current_episode_frames <= 0:
                logger.info("Left X ignored: no episode is pending review")
                print("[按键] 左手 X：当前没有待审核的 episode", flush=True)
                return False

            dagger_events.phase = DAggerPhase.PAUSED
            engine.pause()
            if args.enable_mobile:
                robot.stop_base()
            if not request_save("left X pressed", wait=True):
                return False

            correction_open = False
            rotation_pending = False
            episode_pending_review = False
            logger.info("Episode %d approved; remaining PAUSED without reset.", requested_saves - 1)
            print(
                f"[按键] 左手 X：episode {requested_saves - 1} 已通过并保存；保持暂停，不复位",
                flush=True,
            )
            return True

        session_complete = False
        while not session_complete:
            if worker_status.error is not None:
                raise RuntimeError("Dataset worker failed") from worker_status.error

            loop_started_at = time.perf_counter()
            dual_goals = vr_monitor.get_latest_goal_nowait()
            now = time.monotonic()
            current_vr_goals = (
                dual_goals.get("left") if dual_goals else None,
                dual_goals.get("right") if dual_goals else None,
            )
            received_new_vr_packet = any(
                current is not previous
                for current, previous in zip(current_vr_goals, previous_vr_goals, strict=True)
            )
            if received_new_vr_packet:
                last_vr_packet_at = now
                previous_vr_goals = current_vr_goals
                if vr_stale_reported:
                    logger.info("VR data resumed; remaining PAUSED until an explicit controller action")
                    vr_stale_reported = False

            signals = vr_controls.poll(dual_goals)

            if signals.discard:
                discard_episode()
                _sleep_remaining(loop_started_at, args.fps)
                continue

            if signals.finish_episode:
                episode_finished = approve_episode()
                if episode_finished and requested_saves >= args.num_episodes:
                    session_complete = True
                _sleep_remaining(loop_started_at, args.fps)
                continue

            # An episode must be explicitly approved or discarded before any
            # other DAgger transition is accepted.
            if episode_pending_review:
                _sleep_remaining(loop_started_at, args.fps)
                continue

            if signals.pause_resume:
                print("[按键] 右手 A：切换暂停 / 自主运行", flush=True)
                if dagger_events.phase == DAggerPhase.PAUSED and correction_open:
                    logger.warning("Finish or resume the interrupted correction with right B, or discard with left Y")
                else:
                    dagger_events.request_transition("pause_resume")

            if signals.correction:
                print("[按键] 右手 B：切换开始 / 结束 episode 录制", flush=True)
                dagger_events.request_transition("correction")

            transition = dagger_events.consume_transition()
            if transition is not None:
                old_phase, new_phase = transition
                logger.info("DAgger phase: %s -> %s", old_phase.value, new_phase.value)

                if old_phase == DAggerPhase.AUTONOMOUS and new_phase == DAggerPhase.PAUSED:
                    engine.pause()
                    if args.enable_mobile:
                        robot.stop_base()

                elif old_phase == DAggerPhase.PAUSED and new_phase == DAggerPhase.AUTONOMOUS:
                    engine.reset()
                    engine.resume()
                    left_arm.reset_tracking_reference()
                    right_arm.reset_tracking_reference()

                elif old_phase == DAggerPhase.PAUSED and new_phase == DAggerPhase.CORRECTING:
                    current_joints = read_state_observation(robot, args.enable_head, args.enable_mobile)
                    sync_teleop_targets_to_observation(
                        current_joints,
                        left_arm,
                        right_arm,
                        head_control,
                    )
                    correction_open = True

                elif old_phase == DAggerPhase.CORRECTING and new_phase == DAggerPhase.PAUSED:
                    if args.enable_mobile:
                        robot.stop_base()
                    correction_open = False
                    if not args.record_autonomous:
                        episode_pending_review = current_episode_frames > 0
                        if episode_pending_review:
                            logger.info(
                                "Episode is pending review: Left X=approve/save, Left Y=discard"
                            )
                            print(
                                f"[待审核] 已录制 {current_episode_frames} 帧：左手 X=通过保存，左手 Y=丢弃",
                                flush=True,
                            )
                    elif rotation_pending:
                        request_save("deferred continuous boundary")

                    if requested_saves >= args.num_episodes:
                        session_complete = True
                        continue

            phase = dagger_events.phase
            if phase != DAggerPhase.PAUSED:
                vr_is_stale = last_vr_packet_at is None or now - last_vr_packet_at > args.vr_stale_timeout_s
                if vr_is_stale:
                    dagger_events.phase = DAggerPhase.PAUSED
                    engine.pause()
                    if args.enable_mobile:
                        robot.stop_base()
                    left_arm.reset_tracking_reference()
                    right_arm.reset_tracking_reference()
                    if not vr_stale_reported:
                        logger.error(
                            "VR data is stale; forcing PAUSED. Reconnect, then explicitly resume with right A "
                            "or continue an interrupted correction with right B."
                        )
                        vr_stale_reported = True
                    _sleep_remaining(loop_started_at, args.fps)
                    continue

            if phase == DAggerPhase.PAUSED:
                if rerun_started:
                    try:
                        paused_joint_observation = read_state_observation(
                            robot,
                            args.enable_head,
                            args.enable_mobile,
                        )
                        paused_camera_observation, missing_cameras = read_camera_observations(
                            robot.cameras,
                            camera_read_states,
                        )
                        if not missing_cameras:
                            paused_camera_observation = resize_camera_observations(
                                paused_camera_observation,
                                schema.image_shapes,
                            )
                            log_observation_to_rerun(
                                {**paused_joint_observation, **paused_camera_observation}
                            )
                    except Exception as exc:
                        logger.warning(
                            "Paused-state Rerun capture stopped; recording is unaffected: %s",
                            exc,
                        )
                        rerun_started = False
                _sleep_remaining(loop_started_at, args.fps)
                continue

            left_goal = dual_goals.get("left") if dual_goals else None
            right_goal = dual_goals.get("right") if dual_goals else None

            if phase == DAggerPhase.CORRECTING:
                # Do not fabricate repeated expert frames during a short VR packet gap.
                if not dual_goals:
                    if args.enable_mobile:
                        robot.stop_base()
                    _sleep_remaining(loop_started_at, args.fps)
                    continue
                left_arm.handle_vr_input(left_goal, gripper_state=None)
                right_arm.handle_vr_input(right_goal, gripper_state=None)
                if head_control is not None:
                    head_control.handle_vr_input(left_goal)

                left_action, left_observation = left_arm.p_control_action(robot)
                right_action, right_observation = right_arm.p_control_action(robot)
                if head_control is not None:
                    head_action, head_observation = head_control.p_control_action(robot)
                else:
                    head_action, head_observation = {}, {}
                if args.enable_mobile:
                    base_action = BASE.get_vr_base_action(right_goal, robot, speed_goal=left_goal)
                    if not base_action:
                        base_action = dict.fromkeys(BASE_FEATURE_NAMES, 0.0)
                    base_observation = read_base_observation(robot)
                else:
                    base_action, base_observation = {}, {}
                action = {**left_action, **right_action, **head_action, **base_action}
                joint_observation = {
                    **left_observation,
                    **right_observation,
                    **head_observation,
                    **base_observation,
                }
            else:
                joint_observation = read_state_observation(robot, args.enable_head, args.enable_mobile)
                action = {}

            camera_observation, missing_cameras = read_camera_observations(
                robot.cameras,
                camera_read_states,
            )
            if missing_cameras:
                if args.enable_mobile:
                    robot.stop_base()
                _sleep_remaining(loop_started_at, args.fps)
                continue
            camera_observation = resize_camera_observations(camera_observation, schema.image_shapes)
            observation = {**joint_observation, **camera_observation}

            if phase == DAggerPhase.AUTONOMOUS:
                action = infer_policy_action(policy_runtime, features, observation, action_names)

            sent_action = robot.send_action(action)
            sent_action = {name: sent_action[name] for name in action_names}
            should_record = args.record_autonomous or phase == DAggerPhase.CORRECTING
            if should_record:
                frame = build_lerobot_frame(
                    features,
                    observation,
                    sent_action,
                    args.task,
                    intervention=phase == DAggerPhase.CORRECTING,
                )
                command_queue.put(DatasetCommand("frame", payload=frame))
                current_episode_frames += 1

            log_observation_to_rerun(observation)

            if args.record_autonomous and current_episode_frames >= episode_frame_limit:
                if phase == DAggerPhase.CORRECTING:
                    rotation_pending = True
                else:
                    request_save("continuous duration reached")
                    if requested_saves >= args.num_episodes:
                        session_complete = True

            elapsed = time.perf_counter() - loop_started_at
            if elapsed > 1.0 / args.fps:
                logger.warning(
                    "Control loop is slower than target: %.1f Hz < %d Hz",
                    1.0 / elapsed,
                    args.fps,
                )
            _sleep_remaining(loop_started_at, args.fps)

        logger.info("Requested episode target reached; stopping collection")

    except KeyboardInterrupt:
        print("\n[DAgger] Ctrl+C received; discarding the current unsaved episode...")
    except BaseException as exc:
        exit_code = 1
        logger.error("DAgger recording failed: %s", exc)
        traceback.print_exc()
    finally:
        if engine_started:
            try:
                policy_runtime.engine.pause()
                policy_runtime.engine.stop()
            except Exception as exc:
                logger.warning("Policy shutdown failed: %s", exc)

        if vr_monitor is not None:
            # monitor_commands() wakes at least once per second, then its own
            # event loop closes the WebSocket and HTTPS servers in finally.
            vr_monitor.is_running = False
        if vr_thread is not None and vr_thread.is_alive():
            vr_thread.join(timeout=7.0)
            if vr_thread.is_alive():
                logger.warning("VR monitor thread did not stop within 7 seconds")

        if exit_code == 0 and robot is not None and left_arm is not None and right_arm is not None:
            try:
                logger.info("Returning both arms to the startup pose before disconnecting")
                move_arms_to_initial_pose(robot, (left_arm, right_arm))
                if head_control is not None:
                    head_control.move_to_initial_position(robot)
                logger.info("Robot returned to the startup pose")
            except Exception as exc:
                logger.warning("Final startup-pose reset failed; continuing with safe disconnect: %s", exc)

        # Stop hardware before potentially slow video finalization.
        safely_disconnect_robot(robot)

        if worker_thread is not None and worker_thread.is_alive():
            stop_ack = threading.Event()
            command_queue.put(DatasetCommand("stop", ack=stop_ack))
            try:
                _wait_for_ack(stop_ack, worker_status)
            except Exception as exc:
                logger.warning("Dataset worker did not acknowledge stop cleanly: %s", exc)
            worker_thread.join(timeout=DATASET_SHUTDOWN_TIMEOUT_S)
            if worker_thread.is_alive():
                logger.error(
                    "Dataset worker did not finish within %.0f seconds; local metadata may be incomplete",
                    DATASET_SHUTDOWN_TIMEOUT_S,
                )
                exit_code = 1
        elif dataset is not None and not worker_status.finalized.is_set():
            try:
                if dataset.has_pending_frames():
                    dataset.clear_episode_buffer(delete_images=True)
                dataset.finalize()
            except Exception as exc:
                logger.error("Dataset cleanup failed: %s", exc)
                exit_code = 1

        if worker_status.error is not None:
            logger.error("Dataset worker error: %s", worker_status.error)
            exit_code = 1

        if rerun_started:
            try:
                import rerun as rr

                rr.disconnect()
                BASE.shutdown_rerun()
            except Exception as exc:
                logger.warning("Rerun shutdown failed: %s", exc)

    return exit_code


def main(argv: list[str] | None = None) -> int:
    return run(parse_args(argv))


if __name__ == "__main__":
    raise SystemExit(main())
