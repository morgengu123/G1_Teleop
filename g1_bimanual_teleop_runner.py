from __future__ import annotations

"""
G1 dual-arm + Inspire hand teleoperation runner.

Data flow
=========
- Arms: Vive Trackers / Mock -> SE(3) calibration -> Pink IK -> G1 arm joints
- Hands: StretchSense OSC -> feature extraction -> RH56 mapping -> G1 hand joints

Usage examples
==============

1) Real trackers + real StretchSense hands:
    ./isaaclab.sh -p scripts/teleop/g1_bimanual_teleop_runner.py \
        --input-source openvr \
        --listen-port 5000

2) Mock arms + real hands:
    ./isaaclab.sh -p scripts/teleop/g1_bimanual_teleop_runner.py \
        --input-source mock \
        --listen-port 5000

3) Hands only debug while keeping arms in hold pose:
    ./isaaclab.sh -p scripts/teleop/g1_bimanual_teleop_runner.py \
        --input-source mock \
        --mock-motion-mode noise \
        --mock-translation-scale 0.0 \
        --mock-orientation-scale-deg 0.0 \
        --listen-port 5000 \
        --print-status

Hand calibration commands
=========================
Type in the terminal and press Enter:
    o   -> capture open reference for both valid hands
    c   -> capture closed reference for both valid hands
    ol  -> capture open reference for left hand only
    or  -> capture open reference for right hand only
    cl  -> capture closed reference for left hand only
    cr  -> capture closed reference for right hand only
    r   -> clear all hand calibration
    rl  -> clear left-hand calibration
    rr  -> clear right-hand calibration
    q   -> quit
"""

import argparse
import asyncio
import math
import os
import sys
import threading
import time
from dataclasses import dataclass
from queue import Empty, Queue
from typing import Dict, Optional

import eigenpy
import numpy as np
import torch

if hasattr(eigenpy, "switchToNumpyArray"):
    eigenpy.switchToNumpyArray()

from isaaclab.app import AppLauncher

THIS_DIR = os.path.dirname(os.path.abspath(__file__))
PARENT_DIR = os.path.dirname(THIS_DIR)
sys.path.insert(0, THIS_DIR)
sys.path.insert(0, PARENT_DIR)

parser = argparse.ArgumentParser(description="G1 dual-arm + StretchSense hand teleoperation runner")

# Arm teleop args
parser.add_argument("--input-source", type=str, default="openvr", choices=["openvr", "mock"])
parser.add_argument("--left-tracker-serial", type=str, default=None)
parser.add_argument("--right-tracker-serial", type=str, default=None)
parser.add_argument("--pos-scale", type=float, default=1.0)
parser.add_argument("--disable-orientation", action="store_true")
parser.add_argument("--control-decimation", type=int, default=1)
parser.add_argument("--debug", action="store_true")

# Mock arm input options
parser.add_argument("--mock-motion-mode", type=str, default="circle", choices=["circle", "figure8", "reach", "noise"])
parser.add_argument("--mock-translation-scale", type=float, default=0.10)
parser.add_argument("--mock-orientation-scale-deg", type=float, default=20.0)
parser.add_argument("--mock-frequency-hz", type=float, default=0.20)

# Wrist workspace clamp
parser.add_argument("--enable-wrist-clamp", action="store_true")
parser.add_argument("--left-x-min", type=float, default=0.05)
parser.add_argument("--left-x-max", type=float, default=0.45)
parser.add_argument("--left-y-min", type=float, default=0.05)
parser.add_argument("--left-y-max", type=float, default=0.35)
parser.add_argument("--left-z-min", type=float, default=0.00)
parser.add_argument("--left-z-max", type=float, default=0.45)
parser.add_argument("--right-x-min", type=float, default=0.05)
parser.add_argument("--right-x-max", type=float, default=0.45)
parser.add_argument("--right-y-min", type=float, default=-0.35)
parser.add_argument("--right-y-max", type=float, default=-0.05)
parser.add_argument("--right-z-min", type=float, default=0.00)
parser.add_argument("--right-z-max", type=float, default=0.45)

# Hand teleop args
parser.add_argument("--listen-ip", type=str, default="0.0.0.0")
parser.add_argument("--listen-port", type=int, default=5000)
parser.add_argument(
    "--command-hz",
    type=float,
    default=0.0,
    help="Max hand update rate in Hz. Use 0 to update every simulation step.",
)
parser.add_argument("--print-status", action="store_true")
parser.add_argument("--status-hz", type=float, default=2.0)
parser.add_argument("--smoothing-alpha", type=float, default=0.99)
parser.set_defaults(auto_capture_open=True)
parser.add_argument("--auto-capture-open", dest="auto_capture_open", action="store_true")
parser.add_argument("--no-auto-capture-open", dest="auto_capture_open", action="store_false")
parser.add_argument("--auto-capture-closed-delay", type=float, default=0.0)
parser.set_defaults(enable_left_hand=True, enable_right_hand=True)
parser.add_argument("--no-left-hand", dest="enable_left_hand", action="store_false")
parser.add_argument("--no-right-hand", dest="enable_right_hand", action="store_false")

#test------------------------------------------------------
#STEP_TEST_ENABLED = True
#STEP_TEST_PERIOD_SEC = 1.0

#STEP_OPEN_TARGETS = np.array(
#    [0.0, 0.10, 0.0, 0.0, 0.10, 0.0, 0.10, 0.0, 0.10, 0.0, 0.10, 0.0],
#    dtype=np.float64,
#)

#STEP_CLOSE_TARGETS = np.array(
#    [1.40, 0.31, 0.50, 0.38, 1.03, 1.14, 1.30, 1.40, 1.30, 1.40, 1.35, 1.45],
#    dtype=np.float64,
#)
#test------------------------------------------------------

AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

import isaaclab.sim as sim_utils
from isaaclab.scene import InteractiveScene
from isaaclab.sim import SimulationContext

from g1_pink_teleop.g1_hand_controller import HAND_TARGET_NAMES, build_g1_hand_controller
from g1_pink_teleop.g1_pink import (
    PINK_BASE_FRAME,
    PINK_LEFT_WRIST_FRAME,
    PINK_RIGHT_WRIST_FRAME,
    build_pink_controller,
    pin_se3_to_transform,
    transform_to_pin_se3,
)
from g1_pink_teleop.g1_pickplace_scene import G1PickPlaceSceneCfg, g1_cfg
from g1_pink_teleop.math_utils import (
    change_basis_position,
    change_basis_rotation,
    invert_transform,
    make_transform,
    scaled_delta,
)
from g1_pink_teleop.mock_dual_trackers import MockDualTrackers
from g1_pink_teleop.openvr_dual_trackers import DualOpenVRTrackers
from g1_pink_teleop.se3_calibrator import SE3DeltaCalibrator
from inspire_rh56_hand_mapper import InspireRH56HandMapper
from stretchsense_feature_extractor import StretchSenseFeatureExtractor
from stretchsense_kinematic_receiver import (
    HANDEDNESS_LEFT,
    HANDEDNESS_RIGHT,
    HandKinematicFrame,
    StretchSenseKinematicReceiver,
)

VR_TO_ROBOT_ROT = np.array(
    [
        [0.0, 1.0, 0.0],
        [0.0, 0.0, 1.0],
        [1.0, 0.0, 0.0],
    ],
    dtype=np.float64,
)

LEFT_TRACKER_MOUNT_EULER_XYZ_DEG = np.array([180.0, 0.0, 0.0], dtype=np.float64)
RIGHT_TRACKER_MOUNT_EULER_XYZ_DEG = np.array([0.0, 0.0, 0.0], dtype=np.float64)
LEFT_TRACKER_MOUNT_OFFSET_M = np.array([0.0, 0.0, 0.0], dtype=np.float64)
RIGHT_TRACKER_MOUNT_OFFSET_M = np.array([0.0, 0.0, 0.0], dtype=np.float64)


@dataclass
class LowPassFilter:
    alpha: float
    prev: Optional[np.ndarray] = None

    def update(self, x: np.ndarray) -> np.ndarray:
        if self.prev is None:
            self.prev = x.copy()
            return x
        y = self.alpha * x + (1.0 - self.alpha) * self.prev
        self.prev = y
        return y


@dataclass
class HandRuntimeState:
    name: str
    handedness: int
    enabled: bool
    extractor: StretchSenseFeatureExtractor
    mapper: InspireRH56HandMapper
    filter: LowPassFilter
    auto_open_done: bool = False
    open_capture_time: Optional[float] = None
    last_countdown_sec: Optional[int] = None
    latest_features: Optional[Dict[str, float]] = None
    latest_targets: Optional[Dict[str, float]] = None


class CommandReader:
    def __init__(self) -> None:
        self._queue: Queue[str] = Queue()
        self._stop_event = threading.Event()
        self._thread = threading.Thread(target=self._worker, daemon=True)

    def start(self) -> None:
        self._thread.start()

    def stop(self) -> None:
        self._stop_event.set()

    def get_nowait(self) -> Optional[str]:
        try:
            return self._queue.get_nowait()
        except Empty:
            return None

    def _worker(self) -> None:
        while not self._stop_event.is_set():
            try:
                line = sys.stdin.readline()
            except Exception:
                return
            if line == "":
                return
            cmd = line.strip().lower()
            if cmd:
                self._queue.put(cmd)


class StretchSenseReceiverThread:
    def __init__(self, listen_ip: str, listen_port: int) -> None:
        self.receiver = StretchSenseKinematicReceiver(
            listen_ip=listen_ip,
            listen_port=listen_port,
            print_summary=False,
        )
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._ready_event = threading.Event()
        self._loop: Optional[asyncio.AbstractEventLoop] = None
        self._start_exception: Optional[BaseException] = None

    def start(self) -> None:
        self._thread.start()
        if not self._ready_event.wait(timeout=5.0):
            raise RuntimeError("StretchSense receiver thread did not start in time.")
        if self._start_exception is not None:
            raise RuntimeError(f"Failed to start StretchSense receiver: {self._start_exception}")

    def stop(self) -> None:
        if self._loop is not None:
            self._loop.call_soon_threadsafe(self._shutdown)
        self._thread.join(timeout=2.0)

    def get_latest_frame(self, handedness: int) -> Optional[HandKinematicFrame]:
        return self.receiver.get_latest_frame(handedness)

    def _run(self) -> None:
        loop = asyncio.new_event_loop()
        self._loop = loop
        asyncio.set_event_loop(loop)
        try:
            loop.run_until_complete(self.receiver.start())
        except BaseException as exc:
            self._start_exception = exc
            self._ready_event.set()
            loop.close()
            return

        self._ready_event.set()
        try:
            loop.run_forever()
        finally:
            self.receiver.stop()
            loop.close()

    def _shutdown(self) -> None:
        self.receiver.stop()
        if self._loop is not None:
            self._loop.stop()


def euler_xyz_deg_to_rotmat(euler_deg: np.ndarray) -> np.ndarray:
    rx, ry, rz = np.deg2rad(euler_deg.astype(np.float64))
    cx, sx = math.cos(rx), math.sin(rx)
    cy, sy = math.cos(ry), math.sin(ry)
    cz, sz = math.cos(rz), math.sin(rz)

    rx_m = np.array([[1.0, 0.0, 0.0], [0.0, cx, -sx], [0.0, sx, cx]], dtype=np.float64)
    ry_m = np.array([[cy, 0.0, sy], [0.0, 1.0, 0.0], [-sy, 0.0, cy]], dtype=np.float64)
    rz_m = np.array([[cz, -sz, 0.0], [sz, cz, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    return rz_m @ ry_m @ rx_m


def convert_steamvr_to_robot_frame(t_vr: np.ndarray) -> np.ndarray:
    r_vr = t_vr[:3, :3]
    p_vr = t_vr[:3, 3]
    r_robot = change_basis_rotation(VR_TO_ROBOT_ROT, r_vr)
    p_robot = change_basis_position(VR_TO_ROBOT_ROT, p_vr)
    return make_transform(r_robot, p_robot)


def apply_mount(delta: np.ndarray, mount: np.ndarray) -> np.ndarray:
    return invert_transform(mount) @ delta @ mount


def clamp_wrist_target_position(
    target_T: np.ndarray,
    x_min: float,
    x_max: float,
    y_min: float,
    y_max: float,
    z_min: float,
    z_max: float,
) -> np.ndarray:
    out = target_T.copy()
    out[0, 3] = np.clip(out[0, 3], x_min, x_max)
    out[1, 3] = np.clip(out[1, 3], y_min, y_max)
    out[2, 3] = np.clip(out[2, 3], z_min, z_max)
    return out


def apply_wrist_workspace_clamp(left_target: np.ndarray, right_target: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    left_target = clamp_wrist_target_position(
        left_target,
        x_min=args_cli.left_x_min,
        x_max=args_cli.left_x_max,
        y_min=args_cli.left_y_min,
        y_max=args_cli.left_y_max,
        z_min=args_cli.left_z_min,
        z_max=args_cli.left_z_max,
    )
    right_target = clamp_wrist_target_position(
        right_target,
        x_min=args_cli.right_x_min,
        x_max=args_cli.right_x_max,
        y_min=args_cli.right_y_min,
        y_max=args_cli.right_y_max,
        z_min=args_cli.right_z_min,
        z_max=args_cli.right_z_max,
    )
    return left_target, right_target


def create_input_source():
    if args_cli.input_source == "mock":
        return MockDualTrackers(
            motion_mode=args_cli.mock_motion_mode,
            translation_scale=args_cli.mock_translation_scale,
            orientation_scale_deg=args_cli.mock_orientation_scale_deg,
            frequency_hz=args_cli.mock_frequency_hz,
            debug=args_cli.debug,
        )

    return DualOpenVRTrackers(
        left_serial=args_cli.left_tracker_serial,
        right_serial=args_cli.right_tracker_serial,
        debug=args_cli.debug,
    )


def reset_hand_state(state: HandRuntimeState) -> None:
    state.extractor.clear_calibration()
    state.filter.prev = None
    state.auto_open_done = False
    state.open_capture_time = None
    state.last_countdown_sec = None
    state.latest_features = None
    state.latest_targets = None


def capture_open_reference(state: HandRuntimeState, frame: Optional[HandKinematicFrame]) -> bool:
    if not state.enabled or frame is None:
        return False
    state.extractor.capture_open_reference(frame)
    state.auto_open_done = True
    state.open_capture_time = time.perf_counter()
    state.last_countdown_sec = None
    print(f"[CALIB] Open reference captured for {state.name} hand.")
    return True


def capture_closed_reference(state: HandRuntimeState, frame: Optional[HandKinematicFrame]) -> bool:
    if not state.enabled or frame is None:
        return False
    if not state.extractor.has_open_reference():
        print(f"[CALIB] Cannot capture closed reference for {state.name} before open reference.")
        return False
    state.extractor.capture_closed_reference(frame)
    state.last_countdown_sec = None
    print(f"[CALIB] Closed reference captured for {state.name} hand.")
    return True


def process_command(
    cmd: str,
    states: Dict[str, HandRuntimeState],
    frames: Dict[str, Optional[HandKinematicFrame]],
) -> tuple[bool, bool]:
    if cmd == "q":
        print("[Runner] Quit requested.")
        return False, False
    if cmd == "re":
        print("[Runner] Scene reset requested.")
        return True, True
    if cmd == "r":
        for state in states.values():
            reset_hand_state(state)
        print("[Runner] Cleared all hand calibration.")
        return True, False
    if cmd == "rl":
        reset_hand_state(states["left"])
        print("[Runner] Cleared left-hand calibration.")
        return True, False
    if cmd == "rr":
        reset_hand_state(states["right"])
        print("[Runner] Cleared right-hand calibration.")
        return True, False
    if cmd == "o":
        capture_open_reference(states["left"], frames["left"])
        capture_open_reference(states["right"], frames["right"])
        return True, False
    if cmd == "ol":
        capture_open_reference(states["left"], frames["left"])
        return True, False
    if cmd == "or":
        capture_open_reference(states["right"], frames["right"])
        return True, False
    if cmd == "c":
        capture_closed_reference(states["left"], frames["left"])
        capture_closed_reference(states["right"], frames["right"])
        return True, False
    if cmd == "cl":
        capture_closed_reference(states["left"], frames["left"])
        return True, False
    if cmd == "cr":
        capture_closed_reference(states["right"], frames["right"])
        return True, False
    print(f"[Runner] Unknown command: {cmd}")
    return True, False


def reset_scene_state(
    sim: SimulationContext,
    scene: InteractiveScene,
    robot,
    default_root_state: torch.Tensor,
    default_joint_pos: torch.Tensor,
    default_joint_vel: torch.Tensor,
) -> torch.Tensor:
    print("[Runner] Resetting scene state to authored defaults...")
    sim.reset()
    scene.reset()
    scene.update(sim.get_physics_dt())

    robot.write_root_pose_to_sim(default_root_state[:, :7])
    robot.write_root_velocity_to_sim(default_root_state[:, 7:])
    robot.write_joint_state_to_sim(default_joint_pos, default_joint_vel)
    robot.set_joint_position_target(default_joint_pos)
    scene.write_data_to_sim()
    sim.step()
    scene.update(sim.get_physics_dt())

    for _ in range(10):
        robot.set_joint_position_target(default_joint_pos)
        scene.write_data_to_sim()
        sim.step()
        scene.update(sim.get_physics_dt())

    print("[Runner] Scene reset complete.")
    return robot.data.joint_pos.clone()


def maybe_auto_capture_open(state: HandRuntimeState, frame: Optional[HandKinematicFrame]) -> None:
    if not state.enabled or frame is None:
        return
    if args_cli.auto_capture_open and not state.auto_open_done:
        capture_open_reference(state, frame)


def maybe_auto_capture_closed(state: HandRuntimeState, frame: Optional[HandKinematicFrame]) -> None:
    if not state.enabled or frame is None:
        return
    if state.extractor.has_closed_reference():
        return
    if args_cli.auto_capture_closed_delay <= 0.0:
        return
    if state.open_capture_time is None:
        return

    remaining = args_cli.auto_capture_closed_delay - (time.perf_counter() - state.open_capture_time)
    if remaining <= 0.0:
        capture_closed_reference(state, frame)
        return

    remaining_sec = int(np.ceil(remaining))
    if remaining_sec != state.last_countdown_sec:
        state.last_countdown_sec = remaining_sec
        print(f"[CALIB] {state.name} hand auto closed capture in {remaining_sec:d}s. Keep that hand fully closed.")


def print_status(states: Dict[str, HandRuntimeState], last_status_time: float) -> float:
    now = time.perf_counter()
    if now - last_status_time < 1.0 / max(args_cli.status_hz, 1e-3):
        return last_status_time

    for side in ("left", "right"):
        state = states[side]
        if not state.enabled or state.latest_targets is None or state.latest_features is None:
            continue
        compact_features = {
            key: round(state.latest_features[key], 3)
            for key in (
                "thumb_opposition",
                "index_proximal_flex",
                "index_distal_flex",
                "middle_proximal_flex",
                "middle_distal_flex",
            )
        }
        compact_targets = {
            key: round(state.latest_targets[key], 3)
            for key in (
                "thumb_opposition",
                "index_proximal",
                "index_distal",
                "middle_proximal",
                "middle_distal",
            )
        }
        print(f"[STATUS] {state.name} features={compact_features} targets={compact_targets}")
    return now


def main() -> None:
    sim_cfg = sim_utils.SimulationCfg(device=args_cli.device)
    sim = SimulationContext(sim_cfg)
    #casual view
    #sim.set_camera_view([2.5, -2.5, 2.0], [0.0, 0.0, 0.9])
    #robot view
    #sim.set_camera_view([1.0, -0.5, 1.6], [0.5, -0.5, 0.8])
    #sim.set_camera_view([1.0, -0.5, 1.8], [0.5, -0.5, 0.8])
    sim.set_camera_view([1.0, -0.05, 0.9], [0.5, -0.5, 0.7])

    scene_cfg = G1PickPlaceSceneCfg(num_envs=1, env_spacing=2.0, replicate_physics=True)
    scene = InteractiveScene(scene_cfg)

    sim.reset()
    scene.reset()
    scene.update(sim.get_physics_dt())

    robot = scene["robot"]

    default_root_state = robot.data.default_root_state.clone()
    default_root_state[:, :3] += scene.env_origins
    robot.write_root_pose_to_sim(default_root_state[:, :7])
    robot.write_root_velocity_to_sim(default_root_state[:, 7:])

    default_joint_pos = robot.data.default_joint_pos.clone()
    default_joint_vel = robot.data.default_joint_vel.clone()
    robot.write_joint_state_to_sim(default_joint_pos, default_joint_vel)
    robot.set_joint_position_target(default_joint_pos)
    scene.write_data_to_sim()
    sim.step()
    scene.update(sim.get_physics_dt())

#---------------test--------------------------
#    if "hands" in g1_cfg.actuators:
#        hands_cfg = g1_cfg.actuators["hands"]
#        print("[HAND_ACTUATOR] stiffness=", getattr(hands_cfg, "stiffness", None))
#        print("[HAND_ACTUATOR] damping=", getattr(hands_cfg, "damping", None))
#        print("[HAND_ACTUATOR] effort_limit_sim=", getattr(hands_cfg, "effort_limit_sim", None))
#        print("[HAND_ACTUATOR] velocity_limit_sim=", getattr(hands_cfg, "velocity_limit_sim", None))
#---------------test--------------------------

    for _ in range(20):
        robot.set_joint_position_target(default_joint_pos)
        scene.write_data_to_sim()
        sim.step()
        scene.update(sim.get_physics_dt())

    hold_joint_pos = robot.data.joint_pos.clone()

    pink_ctrl, left_task, right_task, controlled_joint_indices, left_wrist0_base, right_wrist0_base = build_pink_controller(
        robot=robot,
        sim_device=sim.device,
        robot_cfg=g1_cfg,
    )
    hand_ctrl = build_g1_hand_controller(robot)

    left_mount = make_transform(
        euler_xyz_deg_to_rotmat(LEFT_TRACKER_MOUNT_EULER_XYZ_DEG),
        LEFT_TRACKER_MOUNT_OFFSET_M,
    )
    right_mount = make_transform(
        euler_xyz_deg_to_rotmat(RIGHT_TRACKER_MOUNT_EULER_XYZ_DEG),
        RIGHT_TRACKER_MOUNT_OFFSET_M,
    )

    trackers = create_input_source()
    calibrator = SE3DeltaCalibrator()

    receiver_thread = StretchSenseReceiverThread(
        listen_ip=args_cli.listen_ip,
        listen_port=args_cli.listen_port,
    )
    receiver_thread.start()

    command_reader = CommandReader()
    command_reader.start()

    states = {
        "left": HandRuntimeState(
            name="left",
            handedness=HANDEDNESS_LEFT,
            enabled=args_cli.enable_left_hand,
            extractor=StretchSenseFeatureExtractor(),
            mapper=InspireRH56HandMapper(),
            filter=LowPassFilter(alpha=float(np.clip(args_cli.smoothing_alpha, 0.0, 1.0))),
        ),
        "right": HandRuntimeState(
            name="right",
            handedness=HANDEDNESS_RIGHT,
            enabled=args_cli.enable_right_hand,
            extractor=StretchSenseFeatureExtractor(),
            mapper=InspireRH56HandMapper(),
            filter=LowPassFilter(alpha=float(np.clip(args_cli.smoothing_alpha, 0.0, 1.0))),
        ),
    }

    sim_dt = sim.get_physics_dt()
    control_dt = sim_dt * args_cli.control_decimation
    step_count = 0
    last_arm_joint_targets = None
    last_wait_tracker = 0.0
    last_wait_hand = 0.0
    last_status_time = 0.0
    last_debug_time = 0.0
    last_command_update_time = 0.0
    arm_tracking_frozen = False

    print(f"[INFO] Arm input source: {args_cli.input_source}")
    print("[INFO] Keep both trackers steady for initial arm auto-calibration.")
    print(f"[INFO] StretchSense listener: {args_cli.listen_ip}:{args_cli.listen_port}")
    print(f"[INFO] Left hand enabled: {args_cli.enable_left_hand}")
    print(f"[INFO] Right hand enabled: {args_cli.enable_right_hand}")
    print(f"[INFO] Hand smoothing alpha: {args_cli.smoothing_alpha:.2f}")
    print(f"[INFO] Hand auto open capture: {args_cli.auto_capture_open}")
    print(f"[INFO] Hand auto closed delay: {args_cli.auto_capture_closed_delay:.2f}s")
    print("[INFO] Hand commands: o/c/ol/or/cl/cr/r/rl/rr/re/q")
    if args_cli.enable_wrist_clamp:
        print("[INFO] Wrist workspace clamp is ENABLED.")
    if args_cli.debug:
        print("[DEBUG] hand joint mapping:", hand_ctrl.get_joint_debug_info())

    try:
        while simulation_app.is_running():
            frames = {
                "left": receiver_thread.get_latest_frame(HANDEDNESS_LEFT),
                "right": receiver_thread.get_latest_frame(HANDEDNESS_RIGHT),
            }

            cmd = command_reader.get_nowait()
            if cmd is not None:
                keep_running, reset_scene_requested = process_command(cmd, states, frames)
                if not keep_running:
                    break
                if reset_scene_requested:
                    hold_joint_pos = reset_scene_state(
                        sim=sim,
                        scene=scene,
                        robot=robot,
                        default_root_state=default_root_state,
                        default_joint_pos=default_joint_pos,
                        default_joint_vel=default_joint_vel,
                    )
                    last_arm_joint_targets = None
                    arm_tracking_frozen = False
                    calibrator.reset()
                    last_wait_tracker = 0.0
                    print("[INFO] Scene objects reset. Arms will auto-calibrate again.")
                    continue

            for side in ("left", "right"):
                state = states[side]
                frame = frames[side]
                maybe_auto_capture_open(state, frame)
                maybe_auto_capture_closed(state, frame)

            now = time.perf_counter()
            should_update_commands = True
            if args_cli.command_hz > 0.0:
                should_update_commands = (now - last_command_update_time) >= (1.0 / max(args_cli.command_hz, 1e-3))

            if should_update_commands:
                last_command_update_time = now
                for side in ("left", "right"):
                    state = states[side]
                    frame = frames[side]
                    if not state.enabled or frame is None or not state.extractor.has_open_reference():
                        continue

                    features_obj = state.extractor.extract(frame)
                    raw_targets = state.mapper.map_features(features_obj).as_array()
                    filtered_targets = state.filter.update(raw_targets)
                    state.latest_features = features_obj.as_dict()
                    state.latest_targets = {
                        name: float(filtered_targets[i])
                        for i, name in enumerate(HAND_TARGET_NAMES)
                    }

            active_left_hand_missing = args_cli.enable_left_hand and frames["left"] is None
            active_right_hand_missing = args_cli.enable_right_hand and frames["right"] is None
            if active_left_hand_missing and active_right_hand_missing:
                if now - last_wait_hand > 1.0:
                    print("[WAIT] Waiting for StretchSense frames...")
                    last_wait_hand = now

            (left_T_vr, left_valid), (right_T_vr, right_valid) = trackers.poll()

            full_target = hold_joint_pos.clone()

            if not (left_valid and right_valid):
                if not arm_tracking_frozen:
                    arm_tracking_frozen = True
                    calibrator.reset()
                    print("[WARN] Tracker lost. Freezing current arm pose and waiting for tracking recovery.")
                elif now - last_wait_tracker > 1.0:
                    print("[WAIT] Waiting for both tracker poses to become valid...")
                    last_wait_tracker = now

                if last_arm_joint_targets is not None:
                    full_target[0, controlled_joint_indices] = last_arm_joint_targets
            else:
                if arm_tracking_frozen:
                    curr_joint_pos = robot.data.joint_pos[0].detach().cpu().numpy()
                    pink_ctrl.compute(curr_joint_pos=curr_joint_pos, dt=control_dt)
                    left_wrist0_base = pin_se3_to_transform(
                        pink_ctrl.pink_configuration.get_transform(PINK_LEFT_WRIST_FRAME, PINK_BASE_FRAME)
                    )
                    right_wrist0_base = pin_se3_to_transform(
                        pink_ctrl.pink_configuration.get_transform(PINK_RIGHT_WRIST_FRAME, PINK_BASE_FRAME)
                    )
                    calibrator.reset()
                    arm_tracking_frozen = False
                    print("[INFO] Tracker recovered. Recalibrating arms from the current frozen pose.")

                left_T_robot = convert_steamvr_to_robot_frame(left_T_vr)
                right_T_robot = convert_steamvr_to_robot_frame(right_T_vr)

                if not calibrator.state.calibrated:
                    just_calibrated = calibrator.maybe_calibrate(left_T_robot, right_T_robot, True, True)
                    if just_calibrated:
                        print("[INFO] Arm auto-calibration completed.")
                        if args_cli.debug:
                            print("[DEBUG] left_wrist0_base:\n", left_wrist0_base)
                            print("[DEBUG] right_wrist0_base:\n", right_wrist0_base)

                if calibrator.state.calibrated:
                    left_delta, right_delta = calibrator.compute_delta(left_T_robot, right_T_robot)
                    left_delta = apply_mount(left_delta, left_mount)
                    right_delta = apply_mount(right_delta, right_mount)
                    left_delta = scaled_delta(left_delta, args_cli.pos_scale, not args_cli.disable_orientation)
                    right_delta = scaled_delta(right_delta, args_cli.pos_scale, not args_cli.disable_orientation)

                    left_target = left_wrist0_base @ left_delta
                    right_target = right_wrist0_base @ right_delta
                    if args_cli.enable_wrist_clamp:
                        left_target, right_target = apply_wrist_workspace_clamp(left_target, right_target)

                    left_task.set_target(transform_to_pin_se3(left_target))
                    right_task.set_target(transform_to_pin_se3(right_target))

                    if step_count % args_cli.control_decimation == 0:
                        curr_joint_pos = robot.data.joint_pos[0].detach().cpu().numpy()
                        last_arm_joint_targets = pink_ctrl.compute(curr_joint_pos=curr_joint_pos, dt=control_dt)

                    if last_arm_joint_targets is not None:
                        full_target[0, controlled_joint_indices] = last_arm_joint_targets

                    if args_cli.debug and now - last_debug_time > 0.5:
                        dp_l = np.linalg.norm(left_delta[:3, 3])
                        dp_r = np.linalg.norm(right_delta[:3, 3])
                        print(f"[DEBUG] arm delta_norm L={dp_l:.4f} R={dp_r:.4f}")
                else:
                    if now - last_wait_tracker > 1.0:
                        print("[WAIT] Waiting for arm auto-calibration...")
                        last_wait_tracker = now

            full_target = hand_ctrl.apply_to_full_target(
                full_target,
                left_targets=states["left"].latest_targets if states["left"].enabled else None,
                right_targets=states["right"].latest_targets if states["right"].enabled else None,
            )

            robot.set_joint_position_target(full_target)
#-----------------test-------------------------------------
#            if STEP_TEST_ENABLED:
#                phase = (time.perf_counter() % (2.0 * STEP_TEST_PERIOD_SEC)) < STEP_TEST_PERIOD_SEC
#                step_targets = STEP_CLOSE_TARGETS if phase else STEP_OPEN_TARGETS
#                full_target = hand_ctrl.apply_to_full_target(
#                    full_target,
#                    left_targets=step_targets,
#                   right_targets=step_targets,
#                )
#           else:
#                full_target = hand_ctrl.apply_to_full_target(
#                    full_target,
#                    left_targets=states["left"].latest_targets if states["left"].enabled else None,
#                    right_targets=states["right"].latest_targets if states["right"].enabled else None,
#                )
#
#            robot.set_joint_position_target(full_target)
#-----------------test-------------------------------------
            
            if args_cli.print_status:
                last_status_time = print_status(states, last_status_time)

            if args_cli.debug and now - last_debug_time > 0.5:
                for side in ("left", "right"):
                    state = states[side]
                    if state.latest_targets is not None:
                        print(f"[DEBUG] {side}_targets={state.latest_targets}")
                last_debug_time = now

            scene.write_data_to_sim()
            sim.step()
            scene.update(sim_dt)
            step_count += 1

    except KeyboardInterrupt:
        print("[INFO] User interrupted teleoperation.")
    finally:
        command_reader.stop()
        receiver_thread.stop()
        trackers.shutdown()
        simulation_app.close()


if __name__ == "__main__":
    main()
