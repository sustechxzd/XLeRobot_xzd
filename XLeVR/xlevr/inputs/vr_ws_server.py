"""
VR WebSocket server for receiving controller data from web browsers.
Adapted from the original vr_robot_teleop.py script.
"""

import asyncio
import json
import ssl
import time
import websockets
import numpy as np
import math
import logging
from typing import Dict, Optional, Set
from scipy.spatial.transform import Rotation as R

from .base import BaseInputProvider, ControlGoal, ControlMode
from ..config import XLeVRConfig

logger = logging.getLogger(__name__)

# 高频调试日志开关。需要排查 VR 原始输入时可临时改为 True。
PRINT_VR_ACTIVITY = False
PRINT_HEADSET_POSE = False


class VRControllerState:
    """State tracking for a VR controller."""
    
    def __init__(self, hand: str):
        self.hand = hand
        self.grip_active = False
        self.trigger_active = False
        
        # Position tracking for relative movement
        self.origin_position = None
        self.origin_rotation = None
        
        # Quaternion-based rotation tracking (more stable than Euler)
        self.origin_quaternion = None
        self.accumulated_rotation_quat = None  # Accumulated rotation as quaternion
        
        # Rotation tracking for wrist control
        self.z_axis_rotation = 0.0  # For wrist_roll
        self.x_axis_rotation = 0.0  # For wrist_flex (pitch)
        
        # Position tracking
        self.current_position = None

        # Position reference locked at the moment the grip key is pressed.
        # The reference is expressed in the VR world frame, while the
        # resulting displacement is expressed in the controller's local frame
        # at grip start.  This keeps the control axes fixed during a grip.
        self.grip_reference_position = None
        self.grip_reference_quaternion = None
        
        # Rotation tracking
        self.origin_wrist_angle = 0.0
    
    def reset_grip(self):
        """Reset grip state but preserve trigger state."""
        self.grip_active = False
        self.grip_reference_position = None
        self.grip_reference_quaternion = None
        self.origin_position = None
        self.origin_rotation = None
        self.origin_quaternion = None
        self.accumulated_rotation_quat = None
        self.z_axis_rotation = 0.0
        self.x_axis_rotation = 0.0

    def start_grip_reference(self, position: np.ndarray, quaternion: Optional[np.ndarray]):
        """Lock the position reference and axes for a new grip interval."""
        self.grip_active = True
        self.grip_reference_position = np.asarray(position, dtype=float).copy()
        self.grip_reference_quaternion = (
            np.asarray(quaternion, dtype=float).copy()
            if quaternion is not None
            else None
        )

    def clear_grip_reference(self):
        """Release the grip reference without resetting startup calibration."""
        self.grip_active = False
        self.grip_reference_position = None
        self.grip_reference_quaternion = None

    def position_in_grip_frame(self, position: np.ndarray) -> np.ndarray:
        """Return displacement from grip start in the locked local frame."""
        if self.grip_reference_position is None:
            return np.zeros(3, dtype=float)

        displacement = np.asarray(position, dtype=float) - self.grip_reference_position
        if self.grip_reference_quaternion is None:
            # Euler data may be unavailable on older WebXR clients.  In that
            # case the world axes are the safest fallback.
            return displacement

        try:
            # Q0 maps the controller's grip-start local axes to world axes;
            # applying Q0^-1 maps the world displacement back to those axes.
            return R.from_quat(self.grip_reference_quaternion).inv().apply(displacement)
        except (ValueError, TypeError) as exc:
            logger.warning("Invalid grip reference quaternion for %s hand: %s", self.hand, exc)
            return displacement
    
    def reset_origin(self):
        """Reset origin position and rotation for auto-control mode."""
        self.clear_grip_reference()
        self.origin_position = None
        self.origin_rotation = None
        self.origin_quaternion = None
        self.accumulated_rotation_quat = None
        self.z_axis_rotation = 0.0
        self.x_axis_rotation = 0.0


class VRWebSocketServer(BaseInputProvider):
    """WebSocket server for VR controller input."""
    
    def __init__(self, command_queue: asyncio.Queue, config: XLeVRConfig, print_only: bool = False):
        super().__init__(command_queue)
        self.config = config
        self.clients: Set = set()
        self.active_client = None
        self.stream_id = 0
        self.latest_pair = None
        self.server = None
        self.print_only = print_only  # New flag for print-only mode
        
        # Controller states
        self.left_controller = VRControllerState("left")
        self.right_controller = VRControllerState("right")
        
        # Robot state tracking (for relative position calculation)
        self.left_arm_origin_position = None
        self.right_arm_origin_position = None
    
    def setup_ssl(self) -> Optional[ssl.SSLContext]:
        """Setup SSL context for WebSocket server."""
        # Automatically generate SSL certificates if they don't exist
        if not self.config.ssl_files_exist:
            logger.info("SSL certificates not found for WebSocket server, attempting to generate them...")
            if not self.config.ensure_ssl_certificates():
                logger.error("Failed to generate SSL certificates for WebSocket server")
                return None
        
        ssl_context = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
        try:
            ssl_context.load_cert_chain(certfile=self.config.certfile, keyfile=self.config.keyfile)
            logger.info("SSL certificate and key loaded successfully for WebSocket server")
            return ssl_context
        except ssl.SSLError as e:
            logger.error(f"Error loading SSL cert/key: {e}")
            return None
    
    async def start(self):
        """Start the WebSocket server."""
        if not self.config.enable_vr:
            logger.info("VR WebSocket server disabled in configuration")
            return
        
        ssl_context = self.setup_ssl()
        if ssl_context is None:
            logger.error("Failed to setup SSL for WebSocket server")
            return
        
        host = self.config.host_ip
        port = self.config.websocket_port
        
        try:
            self.server = await websockets.serve(
                self.websocket_handler, 
                host, 
                port, 
                ssl=ssl_context
            )
            self.is_running = True
            logger.info(f"VR WebSocket server running on wss://{host}:{port}")
        except Exception as e:
            logger.error(f"Failed to start WebSocket server: {e}")
    
    async def stop(self):
        """Stop the WebSocket server."""
        self.is_running = False
        if self.server:
            self.server.close()
            await self.server.wait_closed()
            logger.info("VR WebSocket server stopped")
    
    async def websocket_handler(self, websocket, path=None):
        """Handle WebSocket connections from VR controllers."""
        client_address = websocket.remote_address
        logger.info(f"VR client connected: {client_address}")
        self.clients.add(websocket)
        
        try:
            async for message in websocket:
                try:
                    data = json.loads(message)
                    if self.active_client is not websocket:
                        # 只有真正发送手柄帧的新连接才能接管，忽略旧连接的迟到消息。
                        if websocket not in self.clients or not ("leftController" in data and "rightController" in data):
                            continue
                        self.clients.discard(self.active_client)
                        self.active_client = websocket
                        self.stream_id += 1
                        self.latest_pair = None
                        self.left_controller.reset_origin()
                        self.right_controller.reset_origin()
                    await self.process_controller_data(data)
                except json.JSONDecodeError:
                    logger.warning(f"Received non-JSON message: {message}")
                except Exception as e:
                    logger.error(f"Error processing VR data: {e}")
                    # Add more context for debugging
                    logger.error(f"Data that caused error: {data}")
                    import traceback
                    logger.error(f"Traceback: {traceback.format_exc()}")
        
        except websockets.exceptions.ConnectionClosedOK:
            logger.info(f"VR client {client_address} disconnected normally")
        except websockets.exceptions.ConnectionClosedError as e:
            logger.warning(f"VR client {client_address} disconnected with error: {e}")
        except Exception as e:
            logger.error(f"Unexpected error with VR client {client_address}: {e}")
        finally:
            self.clients.discard(websocket)
            if self.active_client is websocket:
                self.active_client = None
                self.latest_pair = None
                await self.handle_grip_release('left')
                await self.handle_grip_release('right')
            logger.info(f"VR client {client_address} cleanup complete")
    
    async def process_controller_data(self, data: Dict):
        """Process incoming VR controller data."""
        # 检查是否有摇杆或按钮操作，只在有操作时打印
        has_thumbstick_or_button_activity = False
        thumbstick_info = []
        button_info = []
        
        # 检查左右手柄的摇杆和按钮状态
        for hand in ['leftController', 'rightController']:
            if hand in data:
                controller_data = data[hand]
                hand_name = hand.replace('Controller', '').upper()
                
                # 检查摇杆
                if 'thumbstick' in controller_data:
                    thumbstick = controller_data['thumbstick']
                    x = thumbstick.get('x', 0)
                    y = thumbstick.get('y', 0)
                    # 只在摇杆有实际输入时打印（阈值0.1）
                    if abs(x) > 0.1 or abs(y) > 0.1:
                        has_thumbstick_or_button_activity = True
                        thumbstick_info.append(f"[{hand_name}] Thumbstick: x={x:.2f}, y={y:.2f}")
                
                # 检查按钮
                if 'buttons' in controller_data:
                    buttons = controller_data['buttons']
                    pressed_buttons = []
                    for button_name, is_pressed in buttons.items():
                        if is_pressed:
                            has_thumbstick_or_button_activity = True
                            pressed_buttons.append(button_name)
                    
                    if pressed_buttons:
                        button_info.append(f"[{hand_name}] Buttons: {', '.join(pressed_buttons)}")
        
        # 只在有操作时打印
        if PRINT_VR_ACTIVITY and has_thumbstick_or_button_activity:
            print(f"[VR_WS] Activity detected:")
            for info in thumbstick_info:
                print(f"  {info}")
            for info in button_info:
                print(f"  {info}")
        
        # Process headset data if available
        if 'headset' in data:
            headset_data = data['headset']
            if headset_data and headset_data.get('position'):
                pos = headset_data['position']
                rot = headset_data.get('rotation', {})
                quat = headset_data.get('quaternion', {})
                
                if PRINT_HEADSET_POSE:
                    print(
                        f"[VR_WS] Headset - Position: "
                        f"[{pos.get('x', 0):.3f}, {pos.get('y', 0):.3f}, {pos.get('z', 0):.3f}], "
                        f"Rotation: [{rot.get('x', 0):.1f}, {rot.get('y', 0):.1f}, "
                        f"{rot.get('z', 0):.1f}]"
                    )
                
                # Create headset ControlGoal
                headset_position = np.array([pos.get('x', 0), pos.get('y', 0), pos.get('z', 0)])
                headset_goal = ControlGoal(
                    arm="headset",
                    mode=ControlMode.POSITION_CONTROL,
                    target_position=headset_position,
                    wrist_roll_deg=rot.get('y', 0),  # Yaw rotation
                    wrist_flex_deg=rot.get('x', 0),   # Pitch rotation
                    metadata={
                        "source": "vr_headset",
                        "relative_position": False,
                        "vr_position": headset_position.tolist(),
                        "rotation": rot,
                        "quaternion": quat
                    }
                )
                await self.send_goal(headset_goal)
        
        # 发布同一帧的双手快照，避免从异步队列取到跨帧或跨连接的组合。
        left = right = None
        received_at = time.monotonic()
        if 'leftController' in data:
            left = await self.process_single_controller('left', data['leftController'])
        
        if 'rightController' in data:
            right = await self.process_single_controller('right', data['rightController'])
        if left is not None and right is not None:
            self.latest_pair = (received_at, self.stream_id, left, right)
    
    async def process_single_controller(self, hand: str, data: Dict):
        """Process data for a single controller."""
        position = data.get('position', {})
        rotation = data.get('rotation', {})
        quaternion = data.get('quaternion', {})  # Get quaternion data directly
        grip_active = data.get('gripActive', False)
        trigger = data.get('trigger', 0)
        thumbstick = data.get('thumbstick', {})
        buttons = data.get('buttons', {})
        
        controller = self.left_controller if hand == 'left' else self.right_controller
        
        # Handle trigger for gripper control
        trigger_active = trigger > 0.5
        if trigger_active != controller.trigger_active:
            controller.trigger_active = trigger_active
            
            # Send gripper control goal - do not specify mode to avoid interfering with position control
            # Reverse behavior: gripper open by default, closes when trigger pressed
            gripper_goal = ControlGoal(
                arm=hand,
                gripper_closed=not trigger_active,  # Inverted: closed when trigger NOT active
                metadata={
                    "source": "vr_trigger",
                    "trigger": trigger,
                    "trigger_active": trigger_active,
                    "thumbstick": thumbstick,
                    "grip_active": grip_active,
                    "buttons": buttons,
                }
            )
            await self.send_goal(gripper_goal)
            
            logger.info(f"🤏 {hand.upper()} gripper {'OPENED' if trigger_active else 'CLOSED'}")
        
        # 持续发送控制器姿态；上层控制器根据 grip_active 决定是否应用运动增量。
        # 检查是否有位置数据
        if position and all(k in position for k in ['x', 'y', 'z']):
            position_array = np.array([
                position.get('x', 0),
                position.get('y', 0),
                position.get('z', 0),
            ], dtype=float)

            # grip 按下的这一帧锁定手柄局部坐标系。之后即使头部 yaw
            # 改变，位置增量仍会投影到这一次按下时的固定坐标轴。
            current_quaternion = None
            if quaternion and all(k in quaternion for k in ['x', 'y', 'z', 'w']):
                current_quaternion = np.array([
                    quaternion['x'], quaternion['y'], quaternion['z'], quaternion['w']
                ], dtype=float)
            elif rotation:
                try:
                    current_quaternion = self.euler_to_quaternion(rotation)
                except (KeyError, TypeError, ValueError):
                    current_quaternion = None

            if grip_active and not controller.grip_active:
                controller.start_grip_reference(position_array, current_quaternion)
                logger.info(
                    "🔒 %s grip reference locked at position=%s",
                    hand.upper(),
                    np.round(position_array, 4).tolist(),
                )
            elif not grip_active and controller.grip_active:
                controller.clear_grip_reference()
                logger.info("🔓 %s grip reference released", hand.upper())

            # 如果还没有设置原点，设置当前位置为原点
            if controller.origin_position is None:
                controller.origin_position = position_array.copy()
                
                # 设置四元数原点
                if current_quaternion is not None:
                    controller.origin_quaternion = current_quaternion.copy()
                else:
                    controller.origin_quaternion = self.euler_to_quaternion(rotation) if rotation else None
                
                controller.accumulated_rotation_quat = controller.origin_quaternion
                controller.z_axis_rotation = 0.0
                controller.x_axis_rotation = 0.0
                
                # 发送重置信号
                reset_goal = ControlGoal(
                    arm=hand,
                    mode=ControlMode.POSITION_CONTROL,
                    target_position=None,
                    metadata={
                        "source": f"vr_auto_reset_{hand}",
                        "reset_target_to_current": True,
                        "trigger": trigger,
                        "trigger_active": trigger_active,
                        "thumbstick": thumbstick,
                        "grip_active": grip_active,
                        "buttons": buttons,
                    }
                )
                await self.send_goal(reset_goal)
                logger.info(f"🎯 {hand.upper()} auto-activated - controlling {hand} arm")
            
            # 未按下 grip 时继续发送世界坐标，供上层在下一次按下时建立
            # 基准；按下 grip 后发送“抓取起点局部坐标系”中的位移。
            if controller.grip_active:
                control_position = controller.position_in_grip_frame(position_array)
                coordinate_frame = "controller_grip_start_local"
                source = "vr_grip_reference_position"
                relative_position = True
            else:
                control_position = position_array
                coordinate_frame = "vr_world"
                source = "vr_absolute_position"
                relative_position = False

            absolute_position = control_position * self.config.vr_to_robot_scale
            
            # 计算手腕旋转
            if controller.origin_quaternion is not None:
                if quaternion and all(k in quaternion for k in ['x', 'y', 'z', 'w']):
                    current_quat = np.array([quaternion['x'], quaternion['y'], quaternion['z'], quaternion['w']])
                    self.update_quaternion_rotation_direct(controller, current_quat)
                else:
                    self.update_quaternion_rotation(controller, rotation)
                
                controller.z_axis_rotation = self.extract_roll_from_quaternion(controller.accumulated_rotation_quat, controller.origin_quaternion)
                controller.x_axis_rotation = self.extract_pitch_from_quaternion(controller.accumulated_rotation_quat, controller.origin_quaternion)
            
            # 创建手柄姿态目标；grip 按下时 target_position 是固定局部
            # 参考系中的位移，未按下时仍是世界坐标。
            goal = ControlGoal(
                arm=hand,
                mode=ControlMode.POSITION_CONTROL,
                target_position=absolute_position,
                wrist_roll_deg=-controller.z_axis_rotation,
                wrist_flex_deg=-controller.x_axis_rotation,
                metadata={
                    "source": source,
                    "relative_position": relative_position,
                    "coordinate_frame": coordinate_frame,
                    "vr_position": position_array.tolist(),
                    "control_position": control_position.tolist(),
                    "scaled_position": absolute_position.tolist(),
                    "grip_reference_position": (
                        controller.grip_reference_position.tolist()
                        if controller.grip_reference_position is not None else None
                    ),
                    "trigger": trigger,
                    "trigger_active": trigger_active,
                    "thumbstick": thumbstick,
                    "grip_active": grip_active,
                    "buttons": buttons,
                }
            )
            await self.send_goal(goal)
            return goal
        
        # 保留原有的squeeze键逻辑作为备用（可选）
        # 如果你想完全移除squeeze键控制，可以注释掉下面的代码
        """
        # Handle grip button for arm movement control (original logic)
        if grip_active:
            if not controller.grip_active:
                print_pose()
                # Grip just activated - set origin and reset target position
                controller.grip_active = True
                # Convert position dict to numpy array for proper subtraction later
                controller.origin_position = np.array([position.get('x', 0), position.get('y', 0), position.get('z', 0)])
                
                # Use quaternion data directly if available, otherwise fall back to Euler conversion
                if quaternion and all(k in quaternion for k in ['x', 'y', 'z', 'w']):
                    controller.origin_quaternion = np.array([quaternion['x'], quaternion['y'], quaternion['z'], quaternion['w']])
                    controller.origin_rotation = controller.origin_quaternion  # Store for compatibility
                else:
                    # Fallback to Euler angle conversion
                    controller.origin_quaternion = self.euler_to_quaternion(rotation) if rotation else None
                    controller.origin_rotation = controller.origin_quaternion
                
                controller.accumulated_rotation_quat = controller.origin_quaternion
                controller.z_axis_rotation = 0.0
                controller.x_axis_rotation = 0.0
                
                # Send reset signal to control loop to reset target position to current robot position
                reset_goal = ControlGoal(
                    arm=hand,
                    mode=ControlMode.POSITION_CONTROL,  # Keep in position control
                    target_position=None,  # Special signal
                    metadata={
                        "source": f"vr_grip_reset_{hand}",
                        "reset_target_to_current": True,  # Signal to reset target to current position
                        "trigger": trigger,
                        "trigger_active": trigger_active,
                        "thumbstick": thumbstick
                    }
                )
                await self.send_goal(reset_goal)
                
                logger.info(f"🔒 {hand.upper()} grip activated - controlling {hand} arm (target reset to current position)")
            
            # Compute target position
            if controller.origin_position is not None:
                # Convert position dict to numpy array for proper subtraction
                position_array = np.array([position.get('x', 0), position.get('y', 0), position.get('z', 0)])
                
                # Ensure origin_position is a numpy array
                if isinstance(controller.origin_position, dict):
                    # If origin_position is still a dict, convert it to numpy array
                    logger.warning(f"origin_position was dict, converting to numpy array for {hand} controller")
                    controller.origin_position = np.array([controller.origin_position.get('x', 0), controller.origin_position.get('y', 0), controller.origin_position.get('z', 0)])
                elif not isinstance(controller.origin_position, np.ndarray):
                    # If origin_position is neither dict nor numpy array, log warning and skip
                    logger.warning(f"origin_position is {type(controller.origin_position)}, skipping position calculation for {hand} controller")
                    return
                
                relative_delta = (position_array - controller.origin_position) * self.config.vr_to_robot_scale
                
                # Calculate Z-axis rotation for wrist_roll control
                # Calculate X-axis rotation for wrist_flex control
                if controller.origin_quaternion is not None:
                    # Update quaternion-based rotation tracking
                    if quaternion and all(k in quaternion for k in ['x', 'y', 'z', 'w']):
                        # Use quaternion data directly
                        current_quat = np.array([quaternion['x'], quaternion['y'], quaternion['z'], quaternion['w']])
                        self.update_quaternion_rotation_direct(controller, current_quat)
                    else:
                        # Fallback to Euler angle conversion
                        self.update_quaternion_rotation(controller, rotation)
                    
                    # Get accumulated rotations from quaternion
                    controller.z_axis_rotation = self.extract_roll_from_quaternion(controller.accumulated_rotation_quat, controller.origin_quaternion)
                    controller.x_axis_rotation = self.extract_pitch_from_quaternion(controller.accumulated_rotation_quat, controller.origin_quaternion)
                
                # Create position control goal
                # Note: We send relative position here, the control loop will handle
                # adding it to the robot's current position
                goal = ControlGoal(
                    arm=hand,
                    mode=ControlMode.POSITION_CONTROL,
                    target_position=relative_delta,  # Relative position delta
                    wrist_roll_deg=-controller.z_axis_rotation,
                    wrist_flex_deg=-controller.x_axis_rotation,
                    metadata={
                        "source": "vr_grip",
                        "relative_position": True,
                        "origin_position": controller.origin_position.tolist(),
                        "trigger": trigger,
                        "trigger_active": trigger_active,
                        "thumbstick": thumbstick
                    }
                )
                await self.send_goal(goal)
        """
    
    async def handle_grip_release(self, hand: str):
        """Handle grip release for a controller."""
        if hand == 'left':
            controller = self.left_controller
        elif hand == 'right':
            controller = self.right_controller
        else:
            return
        
        if controller.grip_active:
            controller.reset_grip()
            
            # Send idle goal to stop arm control
            goal = ControlGoal(
                arm=hand,
                mode=ControlMode.IDLE,
                metadata={
                    "source": "vr_grip_release",
                    "trigger": 0.0,
                    "trigger_active": False,
                    "thumbstick": {}
                }
            )
            await self.send_goal(goal)
            
            logger.info(f"🔓 {hand.upper()} grip released - arm control stopped")
    
    async def handle_trigger_release(self, hand: str):
        """Handle trigger release for a controller."""
        controller = self.left_controller if hand == 'left' else self.right_controller
        
        if controller.trigger_active:
            controller.trigger_active = False
            
            # Send gripper closed goal - reversed behavior: gripper closes when trigger released
            goal = ControlGoal(
                arm=hand,
                gripper_closed=True,  # Close gripper when trigger released
                metadata={
                    "source": "vr_trigger_release",
                    "trigger": 0.0,
                    "trigger_active": False,
                    "thumbstick": {}
                }
            )
            await self.send_goal(goal)
            
            logger.info(f"🤏 {hand.upper()} gripper CLOSED (trigger released)")
    
    def euler_to_quaternion(self, euler_deg: Dict[str, float]) -> np.ndarray:
        """Convert Euler angles in degrees to quaternion [x, y, z, w]."""
        euler_rad = [math.radians(euler_deg['x']), math.radians(euler_deg['y']), math.radians(euler_deg['z'])]
        rotation = R.from_euler('xyz', euler_rad)
        return rotation.as_quat()
    
    def update_quaternion_rotation(self, controller: VRControllerState, current_euler: dict):
        """Update quaternion-based rotation tracking."""
        if not current_euler:
            return
        
        # Convert current Euler to quaternion
        current_quat = self.euler_to_quaternion(current_euler)
        
        # Store current quaternion for accumulated rotation calculation
        controller.accumulated_rotation_quat = current_quat
    
    def update_quaternion_rotation_direct(self, controller: VRControllerState, current_quat: np.ndarray):
        """Update quaternion-based rotation tracking using quaternion data directly."""
        if current_quat is None:
            return
        
        # Store current quaternion for accumulated rotation calculation
        controller.accumulated_rotation_quat = current_quat
    
    def extract_roll_from_quaternion(self, current_quat: np.ndarray, origin_quat: np.ndarray) -> float:
        """Extract roll rotation around Z-axis from relative quaternion rotation."""
        if current_quat is None or origin_quat is None:
            return 0.0
        
        try:
            # Calculate relative rotation quaternion (from origin to current)
            origin_rotation = R.from_quat(origin_quat)
            current_rotation = R.from_quat(current_quat)
            relative_rotation = current_rotation * origin_rotation.inv()
            
            # Project the relative rotation onto the Z-axis (roll)
            # Get the rotation vector (axis-angle representation)
            rotvec = relative_rotation.as_rotvec()
            
            # The Z-component of the rotation vector represents rotation around Z-axis (roll)
            z_rotation_rad = rotvec[2]
            z_rotation_deg = -np.degrees(z_rotation_rad)
            
            return z_rotation_deg
        except Exception as e:
            logger.warning(f"Error extracting roll from quaternion: {e}")
            return 0.0
    
    def extract_pitch_from_quaternion(self, current_quat: np.ndarray, origin_quat: np.ndarray) -> float:
        """Extract pitch rotation around X-axis from relative quaternion rotation."""
        if current_quat is None or origin_quat is None:
            return 0.0
        
        try:
            # Calculate relative rotation quaternion (from origin to current)
            origin_rotation = R.from_quat(origin_quat)
            current_rotation = R.from_quat(current_quat)
            relative_rotation = current_rotation * origin_rotation.inv()
            
            # Project the relative rotation onto the X-axis (pitch)
            # Get the rotation vector (axis-angle representation)
            rotvec = relative_rotation.as_rotvec()
            
            # The X-component of the rotation vector represents rotation around X-axis (pitch)
            x_rotation_rad = rotvec[0]
            x_rotation_deg = np.degrees(x_rotation_rad)
            
            return x_rotation_deg
        except Exception as e:
            logger.warning(f"Error extracting pitch from quaternion: {e}")
            return 0.0
    
    async def send_goal(self, goal: ControlGoal):
        """Send a control goal to the command queue or print it if in print-only mode."""
        if self.print_only:
            # Print the ControlGoal in a formatted way
            print(f"\n🎮 ControlGoal:")
            print(f"   Arm: {goal.arm}")
            print(f"   Mode: {goal.mode}")
            if goal.target_position is not None:
                print(f"   Target Position: [{goal.target_position[0]:.3f}, {goal.target_position[1]:.3f}, {goal.target_position[2]:.3f}]")
            if goal.wrist_roll_deg is not None:
                print(f"   Wrist Roll: {goal.wrist_roll_deg:.1f}°")
            if goal.wrist_flex_deg is not None:
                print(f"   Wrist Flex: {goal.wrist_flex_deg:.1f}°")
            if goal.gripper_closed is not None:
                print(f"   Gripper: {'CLOSED' if goal.gripper_closed else 'OPEN'}")
            if goal.metadata:
                print(f"   Metadata: {goal.metadata}")
            print()
        else:
            # Use the parent class method to send to queue
            await super().send_goal(goal)
