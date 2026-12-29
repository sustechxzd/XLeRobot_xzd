from __future__ import annotations

import importlib.util
from pathlib import Path
import sys
from types import ModuleType
from types import SimpleNamespace


# The repository-level pytest interpreter does not include OpenCV.  These tests
# exercise feature wiring only, so a small import stub keeps them hardware- and
# camera-independent.
if importlib.util.find_spec("cv2") is None:
    cv2_stub = ModuleType("cv2")
    cv2_stub.INTER_AREA = 3
    cv2_stub.INTER_LINEAR = 1
    sys.modules["cv2"] = cv2_stub


SCRIPT_PATH = Path(__file__).parents[1] / "examples" / "8_vr_teleop_with_dataset_recording_dagger.py"
SPEC = importlib.util.spec_from_file_location("_dagger_mobile_under_test", SCRIPT_PATH)
assert SPEC is not None and SPEC.loader is not None
DAGGER = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = DAGGER
SPEC.loader.exec_module(DAGGER)


def test_mobile_feature_order_is_arms_then_differential_drive() -> None:
    names = DAGGER.recorded_feature_names(enable_head=False, enable_mobile=True)

    assert len(names) == 14
    assert names[-2:] == ["x.vel", "theta.vel"]
    assert all(name.endswith(".pos") for name in names[:-2])


def test_mobile_state_contains_wheel_feedback_in_policy_order() -> None:
    class FakeBus:
        def __init__(self, responses):
            self.responses = responses

        def sync_read(self, register, motors):
            return self.responses[register]

    class FakeRobot:
        left_arm_motors = ["left_arm_shoulder_pan"]
        right_arm_motors = ["right_arm_shoulder_pan"]
        base_motors = ["base_left_wheel", "base_right_wheel"]
        bus1 = FakeBus({"Present_Position": {"left_arm_shoulder_pan": 1.0}})
        bus2 = FakeBus(
            {
                "Present_Position": {"right_arm_shoulder_pan": 2.0},
                "Present_Velocity": {"base_left_wheel": 10, "base_right_wheel": 20},
            }
        )

        @staticmethod
        def _wheel_raw_to_body(left, right):
            assert (left, right) == (10, 20)
            return {"x.vel": 0.15, "theta.vel": 5.0}

    observation = DAGGER.read_state_observation(
        FakeRobot(),
        enable_head=False,
        enable_mobile=True,
    )

    assert observation == {
        "left_arm_shoulder_pan.pos": 1.0,
        "right_arm_shoulder_pan.pos": 2.0,
        "x.vel": 0.15,
        "theta.vel": 5.0,
    }


def test_two_wheel_send_action_clamps_pos_features_without_key_error() -> None:
    class FakeBus:
        is_connected = True

        def __init__(self, positions):
            self.positions = positions
            self.writes = []

        def sync_read(self, register, motors, *, num_retry):
            assert register == "Present_Position"
            return {motor: self.positions[motor] for motor in motors}

        def sync_write(self, register, values):
            self.writes.append((register, values))

    robot = object.__new__(DAGGER.XLerobot2Wheels)
    robot.config = SimpleNamespace(max_relative_target=10.0)
    robot.left_arm_motors = ["left_arm_shoulder_pan"]
    robot.right_arm_motors = ["right_arm_shoulder_pan"]
    robot.head_motors = ["head_motor_1"]
    robot.base_motors = []
    robot.cameras = {}
    robot.bus1 = FakeBus({"left_arm_shoulder_pan": 0.0, "head_motor_1": 5.0})
    robot.bus2 = FakeBus({"right_arm_shoulder_pan": -2.0})

    sent = robot.send_action(
        {
            "left_arm_shoulder_pan.pos": 25.0,
            "right_arm_shoulder_pan.pos": -22.0,
            "head_motor_1.pos": 8.0,
        }
    )

    assert sent == {
        "left_arm_shoulder_pan.pos": 10.0,
        "right_arm_shoulder_pan.pos": -12.0,
        "head_motor_1.pos": 8.0,
    }
    assert robot.bus1.writes == [
        ("Goal_Position", {"left_arm_shoulder_pan": 10.0}),
        ("Goal_Position", {"head_motor_1": 8.0}),
    ]
    assert robot.bus2.writes == [
        ("Goal_Position", {"right_arm_shoulder_pan": -12.0})
    ]


def test_rgb_encoder_does_not_force_nvenc() -> None:
    encoder = DAGGER.BASE.make_rgb_encoder_config()

    assert encoder.vcodec == "libsvtav1"
