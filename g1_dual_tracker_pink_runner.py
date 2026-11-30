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

Notes
=====
- Keep both trackers still for the initial auto-calibration.
- If wrist orientation is unstable, start with --disable-orientation first.
- If the arm movement is too large or too small, tune --pos-scale.
"""

from __future__ import annotations

import argparse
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
parser.add_argument("--control-decimation", type=int, default=4)

# Mock input options
parser.add_argument("--mock-motion-mode", type=str, default="circle", choices=["circle", "figure8", "reach", "noise"])
parser.add_argument("--mock-translation-scale", type=float, default=0.10)
parser.add_argument("--mock-orientation-scale-deg", type=float, default=20.0)
parser.add_argument("--mock-frequency-hz", type=float, default=0.20)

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
from g1_pink_teleop.g1_pink import build_pink_controller, transform_to_pin_se3
from g1_pink_teleop.g1_scene import G1TeleopSceneCfg, g1_cfg

VR_TO_ROBOT_ROT = np.array(
    [
        [0.0, 0.0, -1.0],
        [1.0, 0.0, 0.0],
        [0.0, -1.0, 0.0],
    ],
    dtype=np.float64,
)

# Alternative mapping kept for reference
# VR_TO_ROBOT_ROT = np.array(
#     [
#         [0.0, 0.0, -1.0],
#         [-1.0, 0.0, 0.0],
#         [0.0, 1.0, 0.0],
#     ],
#     dtype=np.float64,
# )

# Tracker mounting compensation relative to the wrist frame.
# Keep zero for the first run, and tune later if needed.
LEFT_TRACKER_MOUNT_EULER_XYZ_DEG = np.array([0.0, 0.0, 0.0], dtype=np.float64)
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

def main():
    sim_cfg = sim_utils.SimulationCfg(device=args_cli.device)
    sim = SimulationContext(sim_cfg)
    sim.set_camera_view([2.5, -2.5, 2.0], [0.0, 0.0, 0.9])

    scene_cfg = G1TeleopSceneCfg(num_envs=1, env_spacing=2.0, replicate_physics=True)
    scene = InteractiveScene(scene_cfg)

    sim.reset()
    scene.reset()
    scene.update(sim.get_physics_dt())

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

    pink_ctrl, left_task, right_task, controlled_joint_indices, left_wrist0_base, right_wrist0_base = build_pink_controller(
        robot=robot,
        sim_device=sim.device,
        robot_cfg=g1_cfg,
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

    step_count = 0
    last_arm_joint_targets = None
    control_dt = sim_dt * args_cli.control_decimation

    try:
        while simulation_app.is_running():
            (left_T_vr, left_valid), (right_T_vr, right_valid) = trackers.poll()

            if not (left_valid and right_valid):
                now = time.time()
                if now - last_wait_print > 1.0:
                    print("[WARN] Waiting for both tracker poses to become valid...")
                    last_wait_print = now

                robot.set_joint_position_target(hold_joint_pos)
                scene.write_data_to_sim()
                sim.step()
                scene.update(sim_dt)
                continue

            left_T_robot = convert_steamvr_to_robot_frame(left_T_vr)
            right_T_robot = convert_steamvr_to_robot_frame(right_T_vr)

            just_calibrated = False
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

            left_target = left_wrist0_base @ left_delta
            right_target = right_wrist0_base @ right_delta

            left_task.set_target(transform_to_pin_se3(left_target))
            right_task.set_target(transform_to_pin_se3(right_target))

            if args_cli.debug:
                print(f"[DEBUG] left_target_pos={left_target[:3, 3]}")
                print(f"[DEBUG] right_target_pos={right_target[:3, 3]}")

            if step_count % args_cli.control_decimation == 0:
                curr_joint_pos = robot.data.joint_pos[0].detach().cpu().numpy()
                last_arm_joint_targets = pink_ctrl.compute(curr_joint_pos=curr_joint_pos, dt=control_dt)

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
        simulation_app.close()

if __name__ == "__main__":
    main()
