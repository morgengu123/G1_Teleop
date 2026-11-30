"""
G1 dual-arm teleoperation runner using Pink IK.

Usage examples
==============

1) Use mock input without any hardware or SteamVR:
    ./isaaclab.sh -p scripts/teleop/g1_dual_tracker_pink_runner.py \
        --input-source mock

2) Use mock input and only test position control:
    ./isaaclab.sh -p scripts/teleop/g1_dual_tracker_pink_runner.py \
        --input-source mock \
        --disable-orientation

3) Use mock input with a reach-like motion:
    ./isaaclab.sh -p scripts/teleop/g1_dual_tracker_pink_runner.py \
        --input-source mock \
        --mock-motion-mode reach \
        --mock-translation-scale 0.15 \
        --mock-orientation-scale-deg 10 \
        --mock-frequency-hz 0.10

4) Use real Vive trackers from SteamVR:
    ./isaaclab.sh -p scripts/teleop/g1_dual_tracker_pink_runner.py \
        --input-source openvr

5) Use real Vive trackers with explicit left/right serial numbers:
    ./isaaclab.sh -p scripts/teleop/g1_dual_tracker_pink_runner.py \
        --input-source openvr \
        --left-tracker-serial LHR-XXXXXXXX \
        --right-tracker-serial LHR-YYYYYYYY

6) Enable wrist workspace clamp (recommended if collisions are unreliable):
    ./isaaclab.sh -p scripts/teleop/g1_dual_tracker_pink_runner.py \
        --input-source mock \
        --enable-wrist-clamp

Notes
=====
- Keep both trackers still for the initial auto-calibration.
- If wrist orientation is unstable, start with --disable-orientation first.
- If the arm movement is too large or too small, tune --pos-scale.
"""

from __future__ import annotations

import argparse
import csv
import math
import os
import sys
import time

import torch
import eigenpy

if hasattr(eigenpy, "switchToNumpyArray"):
    eigenpy.switchToNumpyArray()

import numpy as np

from isaaclab.app import AppLauncher

# Make sibling package importable:
# scripts/teleop/g1_pink_teleop
THIS_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, THIS_DIR)

parser = argparse.ArgumentParser(description="G1 Dual Vive Tracker / Mock -> Pink IK teleoperation runner")
parser.add_argument("--input-source", type=str, default="openvr", choices=["openvr", "mock"])
parser.add_argument("--left-tracker-serial", type=str, default=None)
parser.add_argument("--right-tracker-serial", type=str, default=None)
parser.add_argument("--pos-scale", type=float, default=1.0)
parser.add_argument("--disable-orientation", action="store_true")
parser.add_argument("--debug", action="store_true")
parser.add_argument("--control-decimation", type=int, default=1)
parser.add_argument(
    "--log-ik-csv",
    type=str,
    nargs="?",
    const=os.path.join(THIS_DIR, "ik_track_log.csv"),
    default=None,
    help="Record per-control-step IK target vs simulated wrist pose to a CSV file. "
    "Use without a value for the default path next to this script.",
)
parser.add_argument("--hand-only-test", action="store_true")
parser.add_argument(
    "--hand-test-motion",
    type=str,
    default="open_close",
    choices=["open_close", "index_only", "thumb_only"],
)
parser.add_argument("--hand-test-period", type=float, default=3.0)
parser.add_argument("--hand-test-max", type=float, default=0.8)

# Mock input options
parser.add_argument("--mock-motion-mode", type=str, default="circle", choices=["circle", "figure8", "reach", "noise"])
parser.add_argument("--mock-translation-scale", type=float, default=0.10)
parser.add_argument("--mock-orientation-scale-deg", type=float, default=20.0)
parser.add_argument("--mock-frequency-hz", type=float, default=0.20)

# Wrist workspace clamp (pelvis/base frame)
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

AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

import isaaclab.sim as sim_utils
from isaaclab.scene import InteractiveScene
from isaaclab.sim import SimulationContext

from g1_pink_teleop.math_utils import (
    change_basis_position,
    change_basis_rotation,
    invert_transform,
    make_transform,
    scaled_delta,
)
from g1_pink_teleop.openvr_dual_trackers import DualOpenVRTrackers
from g1_pink_teleop.mock_dual_trackers import MockDualTrackers
from g1_pink_teleop.se3_calibrator import SE3DeltaCalibrator
from g1_pink_teleop.g1_pink import (
    PINK_BASE_FRAME,
    PINK_LEFT_WRIST_FRAME,
    PINK_RIGHT_WRIST_FRAME,
    build_pink_controller,
    pin_se3_to_transform,
    transform_to_pin_se3,
)
from g1_pink_teleop.g1_pickplace_scene import G1PickPlaceSceneCfg, g1_cfg
from g1_pink_teleop.g1_hand_controller import build_g1_hand_controller

VR_TO_ROBOT_ROT = np.array(
    [
        [0.0, 1.0, 0.0],
        [0.0, 0.0, 1.0],
        [1.0, 0.0, 0.0],
    ],
    dtype=np.float64,
)

# Alternative mapping kept for reference
#VR_TO_ROBOT_ROT = np.array(
#    [
#        [0.0, 0.0, -1.0],
#        [-1.0, 0.0, 0.0],
#        [0.0, 1.0, 0.0],
#    ],
#    dtype=np.float64,
#)
#VR_TO_ROBOT_ROT = np.array(
#    [
#        [-1.0, 0.0, 0.0],
#        [0.0, 0.0, -1.0],
#        [0.0, -1.0, 0.0],
#    ],
#    dtype=np.float64,
#)

# Tracker mounting compensation relative to the wrist frame.
# Keep zero for the first run, and tune later if needed.
LEFT_TRACKER_MOUNT_EULER_XYZ_DEG = np.array([180.0, 0.0, 0.0], dtype=np.float64)
RIGHT_TRACKER_MOUNT_EULER_XYZ_DEG = np.array([0.0, 0.0, 0.0], dtype=np.float64)
LEFT_TRACKER_MOUNT_OFFSET_M = np.array([0.0, 0.0, 0.0], dtype=np.float64)
RIGHT_TRACKER_MOUNT_OFFSET_M = np.array([0.0, 0.0, 0.0], dtype=np.float64)

def euler_xyz_deg_to_rotmat(euler_deg: np.ndarray) -> np.ndarray:
    rx, ry, rz = np.deg2rad(euler_deg.astype(np.float64))
    cx, sx = math.cos(rx), math.sin(rx)
    cy, sy = math.cos(ry), math.sin(ry)
    cz, sz = math.cos(rz), math.sin(rz)

    rx_m = np.array(
        [
            [1.0, 0.0, 0.0],
            [0.0, cx, -sx],
            [0.0, sx, cx],
        ],
        dtype=np.float64,
    )
    ry_m = np.array(
        [
            [cy, 0.0, sy],
            [0.0, 1.0, 0.0],
            [-sy, 0.0, cy],
        ],
        dtype=np.float64,
    )
    rz_m = np.array(
        [
            [cz, -sz, 0.0],
            [sz, cz, 0.0],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )

    return rz_m @ ry_m @ rx_m

def quat_wxyz_to_rotmat(q: np.ndarray) -> np.ndarray:
    """四元数 (w, x, y, z) 转旋转矩阵。"""
    w, x, y, z = (float(v) for v in q)
    norm = math.sqrt(w * w + x * x + y * y + z * z)
    if norm < 1e-12:
        return np.eye(3, dtype=np.float64)
    w, x, y, z = w / norm, x / norm, y / norm, z / norm
    return np.array(
        [
            [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - w * z), 2.0 * (x * z + w * y)],
            [2.0 * (x * y + w * z), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - w * x)],
            [2.0 * (x * z - w * y), 2.0 * (y * z + w * x), 1.0 - 2.0 * (x * x + y * y)],
        ],
        dtype=np.float64,
    )

def rotmat_to_quat_wxyz(r: np.ndarray) -> np.ndarray:
    """旋转矩阵转四元数 (w, x, y, z)，Shepperd 分支法，w 统一取正值。"""
    m = np.asarray(r, dtype=np.float64)
    trace = m[0, 0] + m[1, 1] + m[2, 2]
    if trace > 0.0:
        s = math.sqrt(trace + 1.0) * 2.0
        q = np.array(
            [0.25 * s, (m[2, 1] - m[1, 2]) / s, (m[0, 2] - m[2, 0]) / s, (m[1, 0] - m[0, 1]) / s]
        )
    elif m[0, 0] > m[1, 1] and m[0, 0] > m[2, 2]:
        s = math.sqrt(1.0 + m[0, 0] - m[1, 1] - m[2, 2]) * 2.0
        q = np.array(
            [(m[2, 1] - m[1, 2]) / s, 0.25 * s, (m[0, 1] + m[1, 0]) / s, (m[0, 2] + m[2, 0]) / s]
        )
    elif m[1, 1] > m[2, 2]:
        s = math.sqrt(1.0 + m[1, 1] - m[0, 0] - m[2, 2]) * 2.0
        q = np.array(
            [(m[0, 2] - m[2, 0]) / s, (m[0, 1] + m[1, 0]) / s, 0.25 * s, (m[1, 2] + m[2, 1]) / s]
        )
    else:
        s = math.sqrt(1.0 + m[2, 2] - m[0, 0] - m[1, 1]) * 2.0
        q = np.array(
            [(m[1, 0] - m[0, 1]) / s, (m[0, 2] + m[2, 0]) / s, (m[1, 2] + m[2, 1]) / s, 0.25 * s]
        )
    q = q / np.linalg.norm(q)
    return -q if q[0] < 0.0 else q

def pose7_to_transform(pose: np.ndarray) -> np.ndarray:
    """(x, y, z, qw, qx, qy, qz) 转 4x4 变换矩阵。"""
    return make_transform(quat_wxyz_to_rotmat(pose[3:7]), pose[:3])

def convert_steamvr_to_robot_frame(t_vr: np.ndarray) -> np.ndarray:
    """Convert a pose from SteamVR frame to robot pelvis-aligned frame."""
    r_vr = t_vr[:3, :3]
    p_vr = t_vr[:3, 3]
    r_robot = change_basis_rotation(VR_TO_ROBOT_ROT, r_vr)
    p_robot = change_basis_position(VR_TO_ROBOT_ROT, p_vr)
    return make_transform(r_robot, p_robot)

def apply_mount(delta: np.ndarray, mount: np.ndarray) -> np.ndarray:
    """Apply static tracker-to-wrist mounting compensation."""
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
    """Clamp wrist target position in pelvis/base frame."""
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

def print_actuator_debug_info():
    print("[ACTUATORS] keys:", list(g1_cfg.actuators.keys()))
    for name, cfg in g1_cfg.actuators.items():
        expr = getattr(cfg, "joint_names_expr", None)
        print(f"[ACTUATOR] {name}: joint_names_expr={expr}")

def print_hand_actuator_params() -> None:
    hands_cfg = g1_cfg.actuators.get("hands", None)
    if hands_cfg is None:
        print("[HAND_ACTUATOR] No 'hands' actuator group found in g1_cfg.actuators.")
        return

    for field_name in ("stiffness", "damping", "effort_limit_sim", "velocity_limit_sim"):
        value = getattr(hands_cfg, field_name, None)
        print(f"[HAND_ACTUATOR] {field_name}={value}")

def print_hand_joint_limits(hand_ctrl) -> None:
    debug_info = hand_ctrl.get_joint_debug_info()
    left_names = debug_info["left_joint_names"]
    right_names = debug_info["right_joint_names"]

    def _print_side(side_name: str, joint_names: list[str], lower: np.ndarray | None, upper: np.ndarray | None) -> None:
        if lower is None or upper is None:
            print(f"[HAND_LIMITS] {side_name}: soft joint limits are not available.")
            return

        print(f"[HAND_LIMITS] {side_name}:")
        for name, lo, hi in zip(joint_names, lower, upper):
            lo_deg = np.degrees(float(lo))
            hi_deg = np.degrees(float(hi))
            print(
                f"  - {name}: "
                f"[{float(lo): .4f}, {float(hi): .4f}] rad | "
                f"[{lo_deg: .2f}, {hi_deg: .2f}] deg"
            )

    _print_side("left", left_names, hand_ctrl.left_lower_limits, hand_ctrl.left_upper_limits)
    _print_side("right", right_names, hand_ctrl.right_lower_limits, hand_ctrl.right_upper_limits)

def make_hand_targets(value: float, motion: str) -> dict[str, float]:
    value = float(np.clip(value, 0.0, 1.5))
    open_hand = {
        "thumb_opposition": 0.0,
        "thumb_cmc": 0.0,
        "thumb_mcp": 0.0,
        "thumb_dip": 0.0,
        "index_proximal": 0.0,
        "index_distal": 0.0,
        "middle_proximal": 0.0,
        "middle_distal": 0.0,
        "ring_proximal": 0.0,
        "ring_distal": 0.0,
        "pinky_proximal": 0.0,
        "pinky_distal": 0.0,
    }
    if motion == "open_close":
        close_hand = open_hand.copy()
        close_hand.update(
            {
                "thumb_opposition": 0.5 * value,
                "thumb_cmc": 0.4 * value,
                "thumb_mcp": 0.8 * value,
                "thumb_dip": 0.7 * value,
                "index_proximal": 1.0 * value,
                "index_distal": 1.0 * value,
                "middle_proximal": 1.0 * value,
                "middle_distal": 1.0 * value,
                "ring_proximal": 1.0 * value,
                "ring_distal": 1.0 * value,
                "pinky_proximal": 1.0 * value,
                "pinky_distal": 1.0 * value,
            }
        )
        return close_hand
    if motion == "index_only":
        out = open_hand.copy()
        out["index_proximal"] = 1.0 * value
        out["index_distal"] = 1.0 * value
        return out
    if motion == "thumb_only":
        out = open_hand.copy()
        out["thumb_opposition"] = 0.7 * value
        out["thumb_cmc"] = 0.5 * value
        out["thumb_mcp"] = 1.0 * value
        out["thumb_dip"] = 0.8 * value
        return out
    raise ValueError(f"Unsupported hand test motion: {motion}")

class IkTrackLogger:
    """按控制步记录 IK 目标位姿与仿真实际手腕位姿，用于反推等效跟踪增益。

    目标位姿来自 tracker 链路（``wrist0_base @ delta``），位于 URDF 根系（pelvis）；
    实际位姿取自 ``robot.data.body_pose_w``，并统一换算到 pelvis 坐标系后再比较。
    每行同时给出位置误差模长与旋转误差角，可直接拟合 e_{k+1} = (1 - gain_eff) * e_k。
    """

    SIDES = ("left", "right")

    def __init__(
        self,
        path: str,
        body_names,
        base_body_name: str,
        side_body_names: dict,
    ) -> None:
        self._path = path
        self._base_index = self._resolve_body_index(body_names, base_body_name)
        self._side_indices = {
            side: self._resolve_body_index(body_names, side_body_names[side]) for side in self.SIDES
        }
        self._file = open(path, "w", newline="", encoding="utf-8")
        self._writer = csv.writer(self._file)
        self._writer.writerow(self._header())
        self._rows = 0

    @staticmethod
    def _resolve_body_index(body_names, name: str) -> int:
        names = list(body_names)
        if name not in names:
            raise ValueError(f"Body '{name}' not found in articulation. Available: {names}")
        return names.index(name)

    @staticmethod
    def _header() -> list:
        header = ["t_sec", "step"]
        for side in IkTrackLogger.SIDES:
            tag = "L" if side == "left" else "R"
            header += [f"{tag}_tgt_p{axis}" for axis in "xyz"]
            header += [f"{tag}_tgt_q{axis}" for axis in ("w", "x", "y", "z")]
            header += [f"{tag}_act_p{axis}" for axis in "xyz"]
            header += [f"{tag}_act_q{axis}" for axis in ("w", "x", "y", "z")]
            header += [f"{tag}_err_pos", f"{tag}_err_rot_rad"]
        return header

    def log(self, t_sec: float, step: int, robot, targets: dict) -> None:
        poses = robot.data.body_pose_w[0].detach().cpu().numpy()
        base_inv = invert_transform(pose7_to_transform(poses[self._base_index]))

        row: list = [f"{t_sec:.6f}", step]
        for side in self.SIDES:
            target = np.asarray(targets[side], dtype=np.float64)
            actual = base_inv @ pose7_to_transform(poses[self._side_indices[side]])

            rot_err = target[:3, :3].T @ actual[:3, :3]
            angle = math.acos(float(np.clip((np.trace(rot_err) - 1.0) * 0.5, -1.0, 1.0)))

            row += [float(v) for v in target[:3, 3]]
            row += [float(v) for v in rotmat_to_quat_wxyz(target[:3, :3])]
            row += [float(v) for v in actual[:3, 3]]
            row += [float(v) for v in rotmat_to_quat_wxyz(actual[:3, :3])]
            row += [float(np.linalg.norm(actual[:3, 3] - target[:3, 3])), angle]

        self._writer.writerow(row)
        self._rows += 1
        if self._rows % 200 == 0:
            self._file.flush()

    def close(self) -> None:
        self._file.close()
        print(f"[LOG] IK track log written: {self._path} ({self._rows} rows)")


def main():
    sim_cfg = sim_utils.SimulationCfg(device=args_cli.device)
    sim = SimulationContext(sim_cfg)
    sim.set_camera_view([2.5, -2.5, 2.0], [0.0, 0.0, 0.9])

    scene_cfg = G1PickPlaceSceneCfg(num_envs=1, env_spacing=2.0, replicate_physics=True)
    scene = InteractiveScene(scene_cfg)

    sim.reset()
    scene.reset()
    scene.update(sim.get_physics_dt())

    if args_cli.debug:
        print_actuator_debug_info()

    robot = scene["robot"]

    # Initialize root and joints from the asset defaults.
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

    if args_cli.debug:
        print("[INIT] asset default root state:", robot.data.default_root_state[0, :7])
        print("[INIT] asset default root z:", robot.data.default_root_state[0, 2].item())

    # Let the robot settle for a few frames, then freeze the current full-body pose.
    for _ in range(20):
        robot.set_joint_position_target(default_joint_pos)
        scene.write_data_to_sim()
        sim.step()
        scene.update(sim.get_physics_dt())

    hold_joint_pos = robot.data.joint_pos.clone()

    if args_cli.debug:
        print("[INIT] settled root z:", robot.data.root_pos_w[0, 2].item())

    if args_cli.hand_only_test:
        hand_ctrl = build_g1_hand_controller(robot)
        sim_dt = sim.get_physics_dt()
        start_time = time.perf_counter()
        last_print_time = 0.0

        print("[INFO] Hand-only test mode is ENABLED.")
        print(f"[INFO] Hand test motion: {args_cli.hand_test_motion}")
        print(f"[INFO] Hand test period: {args_cli.hand_test_period:.2f}s")
        print(f"[INFO] Hand test max target: {args_cli.hand_test_max:.2f}")
        print("[INFO] Arms remain at the settled hold pose.")
        print("[INFO] Press Ctrl+C to stop the hand-only test.")
        print_hand_joint_limits(hand_ctrl)
        print_hand_actuator_params()

        if args_cli.debug:
            print("[DEBUG] hand joint mapping:", hand_ctrl.get_joint_debug_info())

        try:
            while simulation_app.is_running():
                elapsed = time.perf_counter() - start_time
                phase = 0.5 * (1.0 + math.sin(2.0 * math.pi * elapsed / max(args_cli.hand_test_period, 1e-3)))
                test_value = args_cli.hand_test_max * phase

                left_targets = make_hand_targets(test_value, args_cli.hand_test_motion)
                right_targets = make_hand_targets(test_value, args_cli.hand_test_motion)

                full_target = hold_joint_pos.clone()
                full_target = hand_ctrl.apply_to_full_target(
                    full_target,
                    left_targets=left_targets,
                    right_targets=right_targets,
                )
                robot.set_joint_position_target(full_target)

                now = time.perf_counter()
                if args_cli.debug and now - last_print_time > 0.5:
                    print(f"[DEBUG] hand_test_value={test_value:.3f}")
                    print(f"[DEBUG] left_hand_targets={left_targets}")
                    last_print_time = now

                scene.write_data_to_sim()
                sim.step()
                scene.update(sim_dt)
        except KeyboardInterrupt:
            print("[INFO] User interrupted hand-only test.")
        finally:
            simulation_app.close()
        return

    pink_ctrl, left_task, right_task, controlled_joint_indices, left_wrist0_base, right_wrist0_base = build_pink_controller(
        robot=robot,
        sim_device=sim.device,
        robot_cfg=g1_cfg,
    )

    ik_logger = None
    if args_cli.log_ik_csv is not None:
        ik_logger = IkTrackLogger(
            path=args_cli.log_ik_csv,
            body_names=robot.data.body_names,
            base_body_name=PINK_BASE_FRAME,
            side_body_names={
                "left": PINK_LEFT_WRIST_FRAME,
                "right": PINK_RIGHT_WRIST_FRAME,
            },
        )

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

    sim_dt = sim.get_physics_dt()
    last_wait_print = 0.0

    print(f"[INFO] Teleop input source: {args_cli.input_source}")
    print("[INFO] Teleop running. Keep both trackers steady for initial auto-calibration.")
    if args_cli.enable_wrist_clamp:
        print("[INFO] Wrist workspace clamp is ENABLED.")
    if ik_logger is not None:
        print(f"[INFO] IK track CSV logging: {args_cli.log_ik_csv}")

    step_count = 0
    last_arm_joint_targets = None
    control_dt = sim_dt * args_cli.control_decimation
    arm_tracking_frozen = False

    try:
        while simulation_app.is_running():
            (left_T_vr, left_valid), (right_T_vr, right_valid) = trackers.poll()

            if not (left_valid and right_valid):
                now = time.time()
                if not arm_tracking_frozen:
                    arm_tracking_frozen = True
                    calibrator.reset()
                    print("[WARN] Tracker lost. Freezing current arm pose and waiting for tracking recovery.")
                elif now - last_wait_print > 1.0:
                    print("[WARN] Waiting for both tracker poses to become valid...")
                    last_wait_print = now

                if last_arm_joint_targets is not None:
                    full_target = hold_joint_pos.clone()
                    full_target[0, controlled_joint_indices] = last_arm_joint_targets
                    robot.set_joint_position_target(full_target)
                else:
                    robot.set_joint_position_target(hold_joint_pos)
                scene.write_data_to_sim()
                sim.step()
                scene.update(sim_dt)
                continue

            left_T_robot = convert_steamvr_to_robot_frame(left_T_vr)
            right_T_robot = convert_steamvr_to_robot_frame(right_T_vr)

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

            if not calibrator.state.calibrated:
                just_calibrated = calibrator.maybe_calibrate(left_T_robot, right_T_robot, True, True)
                if just_calibrated:
                    print("[INFO] Auto-calibration completed.")
                    if args_cli.debug:
                        print("[DEBUG] left_wrist0_base:\n", left_wrist0_base)
                        print("[DEBUG] right_wrist0_base:\n", right_wrist0_base)

            if not calibrator.state.calibrated:
                robot.set_joint_position_target(hold_joint_pos)
                scene.write_data_to_sim()
                sim.step()
                scene.update(sim_dt)
                continue

            left_delta, right_delta = calibrator.compute_delta(left_T_robot, right_T_robot)

            left_delta = apply_mount(left_delta, left_mount)
            right_delta = apply_mount(right_delta, right_mount)

            left_delta = scaled_delta(left_delta, args_cli.pos_scale, not args_cli.disable_orientation)
            right_delta = scaled_delta(right_delta, args_cli.pos_scale, not args_cli.disable_orientation)

            if args_cli.debug:
                dp_l = np.linalg.norm(left_delta[:3, 3])
                dp_r = np.linalg.norm(right_delta[:3, 3])
                print(f"[DEBUG] delta_norm L={dp_l:.4f} R={dp_r:.4f}")

            raw_left_target = left_wrist0_base @ left_delta
            raw_right_target = right_wrist0_base @ right_delta

            left_target = raw_left_target
            right_target = raw_right_target

            if args_cli.enable_wrist_clamp:
                left_target, right_target = apply_wrist_workspace_clamp(left_target, right_target)

            left_task.set_target(transform_to_pin_se3(left_target))
            right_task.set_target(transform_to_pin_se3(right_target))

            if args_cli.debug:
                print(f"[DEBUG] raw_left_target_pos={raw_left_target[:3, 3]}")
                print(f"[DEBUG] raw_right_target_pos={raw_right_target[:3, 3]}")
                print(f"[DEBUG] left_target_pos={left_target[:3, 3]}")
                print(f"[DEBUG] right_target_pos={right_target[:3, 3]}")

            if step_count % args_cli.control_decimation == 0:
                curr_joint_pos = robot.data.joint_pos[0].detach().cpu().numpy()
                last_arm_joint_targets = pink_ctrl.compute(curr_joint_pos=curr_joint_pos, dt=control_dt)
                if ik_logger is not None:
                    ik_logger.log(
                        time.perf_counter(),
                        step_count,
                        robot,
                        {"left": left_target, "right": right_target},
                    )

                if args_cli.debug:
                    curr_ctrl = robot.data.joint_pos[0, controlled_joint_indices].detach()
                    max_delta = torch.max(torch.abs(last_arm_joint_targets - curr_ctrl)).item()
                    print(f"[DEBUG] arm_target_max_delta={max_delta:.3e} (control_dt={control_dt:.4f})")

            if last_arm_joint_targets is not None:
                full_target = hold_joint_pos.clone()
                full_target[0, controlled_joint_indices] = last_arm_joint_targets
                robot.set_joint_position_target(full_target)
            else:
                robot.set_joint_position_target(hold_joint_pos)

            scene.write_data_to_sim()
            sim.step()
            scene.update(sim_dt)

            step_count += 1

    except KeyboardInterrupt:
        print("[INFO] User interrupted teleoperation.")
    finally:
        trackers.shutdown()
        if ik_logger is not None:
            ik_logger.close()
        simulation_app.close()

if __name__ == "__main__":
    main()


