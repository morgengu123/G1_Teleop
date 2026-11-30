# Copyright (c) 2026
# SPDX-License-Identifier: BSD-3-Clause

"""
Dual Vive Tracker teleoperation for Unitree G1 upper body using Pink IK.

Usage example:
    ./isaaclab.sh -p scripts/teleop/g1_dual_tracker_pink_ik.py \
        --headless \
        --left-tracker-serial LHR-XXXXXXXX \
        --right-tracker-serial LHR-YYYYYYYY

Notes:
1. Keep both trackers still in a comfortable "neutral pose" when the script starts.
   The script auto-calibrates on the first frame where both trackers are valid.
2. This version only controls the dual arms. Hand joints are left at their default pose.
3. You may need to tune:
   - VR_TO_ROBOT_ROT
   - LEFT_TRACKER_MOUNT_* / RIGHT_TRACKER_MOUNT_*
   - POSITION_SCALE
   - Pink task costs/gains
"""

from __future__ import annotations

import argparse
import sys
import time
from dataclasses import dataclass

import numpy as np
import openvr
import pinocchio as pin
import torch
from scipy.spatial.transform import Rotation as R

from isaaclab.app import AppLauncher

# -----------------------------------------------------------------------------
# CLI
# -----------------------------------------------------------------------------

parser = argparse.ArgumentParser(description="Dual Vive Tracker -> G1 dual-arm Pink IK teleoperation.")
parser.add_argument("--left-tracker-serial", type=str, default=None, help="SteamVR serial for the left wrist tracker.")
parser.add_argument("--right-tracker-serial", type=str, default=None, help="SteamVR serial for the right wrist tracker.")
parser.add_argument("--disable-orientation", action="store_true", help="Only track wrist positions, ignore orientation.")
parser.add_argument("--pos-scale", type=float, default=1.0, help="Scale factor for tracker translation delta.")
parser.add_argument("--print-debug", action="store_true", help="Print tracker and calibration debug information.")
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

# -----------------------------------------------------------------------------
# Isaac Lab imports after app startup
# -----------------------------------------------------------------------------

import isaaclab.sim as sim_utils
from isaaclab.assets import ArticulationCfg, AssetBaseCfg
from isaaclab.controllers.pink_ik.local_frame_task import LocalFrameTask
from isaaclab.controllers.pink_ik.null_space_posture_task import NullSpacePostureTask
from isaaclab.controllers.pink_ik.pink_ik import PinkIKController
from isaaclab.controllers.pink_ik.pink_ik_cfg import PinkIKControllerCfg
from isaaclab.scene import InteractiveScene, InteractiveSceneCfg
from isaaclab.sim import SimulationContext
from isaaclab.utils import configclass
from isaaclab.utils.assets import ISAACLAB_NUCLEUS_DIR, retrieve_file_path
from isaaclab_assets.robots.unitree import G1_29DOF_CFG

# -----------------------------------------------------------------------------
# User-tunable constants
# -----------------------------------------------------------------------------

# SteamVR frame -> robot pelvis frame
# SteamVR: x right, y up, z backward
# Robot:   x forward, y left, z up
VR_TO_ROBOT_ROT = np.array(
    [
        [0.0, 0.0, -1.0],
        [-1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
    ],
    dtype=np.float64,
)

# If the tracker is strapped with a fixed orientation offset w.r.t. the wrist frame,
# tune these values. Default is identity.
LEFT_TRACKER_MOUNT_EULER_XYZ_DEG = np.array([0.0, 0.0, 0.0], dtype=np.float64)
RIGHT_TRACKER_MOUNT_EULER_XYZ_DEG = np.array([0.0, 0.0, 0.0], dtype=np.float64)

# If you want to compensate tracker offset from the wrist center, tune these.
# Keep zero for the first run.
LEFT_TRACKER_MOUNT_OFFSET_M = np.array([0.0, 0.0, 0.0], dtype=np.float64)
RIGHT_TRACKER_MOUNT_OFFSET_M = np.array([0.0, 0.0, 0.0], dtype=np.float64)

# Pink frame names from the official G1 kinematics asset
PINK_BASE_FRAME = "g1_29dof_with_hand_rev_1_0_pelvis"
PINK_LEFT_WRIST_FRAME = "g1_29dof_with_hand_rev_1_0_left_wrist_yaw_link"
PINK_RIGHT_WRIST_FRAME = "g1_29dof_with_hand_rev_1_0_right_wrist_yaw_link"

# Controlled joints in USD/Isaac Lab naming
CONTROLLED_JOINT_NAMES = [
    "left_shoulder_pitch_joint",
    "left_shoulder_roll_joint",
    "left_shoulder_yaw_joint",
    "left_elbow_joint",
    "left_wrist_pitch_joint",
    "left_wrist_roll_joint",
    "left_wrist_yaw_joint",
    "right_shoulder_pitch_joint",
    "right_shoulder_roll_joint",
    "right_shoulder_yaw_joint",
    "right_elbow_joint",
    "right_wrist_pitch_joint",
    "right_wrist_roll_joint",
    "right_wrist_yaw_joint",
    "waist_yaw_joint",
    "waist_pitch_joint",
    "waist_roll_joint",
]

# -----------------------------------------------------------------------------
# Math helpers
# -----------------------------------------------------------------------------

def make_transform(rot: np.ndarray, trans: np.ndarray) -> np.ndarray:
    t = np.eye(4, dtype=np.float64)
    t[:3, :3] = rot
    t[:3, 3] = trans
    return t


def invert_transform(t: np.ndarray) -> np.ndarray:
    r = t[:3, :3]
    p = t[:3, 3]
    t_inv = np.eye(4, dtype=np.float64)
    t_inv[:3, :3] = r.T
    t_inv[:3, 3] = -r.T @ p
    return t_inv


def quat_wxyz_to_rotmat(quat_wxyz: np.ndarray) -> np.ndarray:
    quat_xyzw = np.array([quat_wxyz[1], quat_wxyz[2], quat_wxyz[3], quat_wxyz[0]], dtype=np.float64)
    return R.from_quat(quat_xyzw).as_matrix()


def rotmat_to_quat_wxyz(rotmat: np.ndarray) -> np.ndarray:
    quat_xyzw = R.from_matrix(rotmat).as_quat()
    return np.array([quat_xyzw[3], quat_xyzw[0], quat_xyzw[1], quat_xyzw[2]], dtype=np.float64)


def pose_to_transform(pos: np.ndarray, quat_wxyz: np.ndarray) -> np.ndarray:
    return make_transform(quat_wxyz_to_rotmat(quat_wxyz), pos)


def transform_to_pin_se3(t: np.ndarray) -> pin.SE3:
    return pin.SE3(t[:3, :3], t[:3, 3])


def pin_se3_to_transform(se3: pin.SE3) -> np.ndarray:
    return make_transform(se3.rotation.copy(), se3.translation.copy())


def euler_xyz_deg_to_rotmat(euler_deg: np.ndarray) -> np.ndarray:
    return R.from_euler("xyz", euler_deg, degrees=True).as_matrix()


def convert_steamvr_transform_to_robot_frame(t_vr: np.ndarray) -> np.ndarray:
    r_vr = t_vr[:3, :3]
    p_vr = t_vr[:3, 3]
    r_robot = VR_TO_ROBOT_ROT @ r_vr
    p_robot = VR_TO_ROBOT_ROT @ p_vr
    return make_transform(r_robot, p_robot)


def apply_mount_correction(delta_tracker: np.ndarray, tracker_mount: np.ndarray) -> np.ndarray:
    # Convert tracker-frame delta into wrist-frame delta.
    return invert_transform(tracker_mount) @ delta_tracker @ tracker_mount


def scaled_delta_transform(delta: np.ndarray, pos_scale: float, keep_orientation: bool) -> np.ndarray:
    out = np.eye(4, dtype=np.float64)
    if keep_orientation:
        out[:3, :3] = delta[:3, :3]
    out[:3, 3] = delta[:3, 3] * pos_scale
    return out


# -----------------------------------------------------------------------------
# OpenVR tracker helpers
# -----------------------------------------------------------------------------

@dataclass
class TrackerPose:
    serial: str
    index: int
    transform_vr: np.ndarray


class DualTrackerReader:
    def __init__(self, left_serial: str | None, right_serial: str | None, print_debug: bool = False):
        self.left_serial = left_serial
        self.right_serial = right_serial
        self.print_debug = print_debug

        try:
            self.vr = openvr.init(openvr.VRApplication_Other)
        except Exception as exc:
            print(f"[ERROR] Failed to initialize SteamVR/OpenVR: {exc}")
            sys.exit(1)

        self.poses = (openvr.TrackedDevicePose_t * openvr.k_unMaxTrackedDeviceCount)()
        self.left_index: int | None = None
        self.right_index: int | None = None
        self.left_serial_resolved: str | None = None
        self.right_serial_resolved: str | None = None

        self._resolve_trackers()

    def shutdown(self):
        try:
            openvr.shutdown()
        except Exception:
            pass

    def _list_trackers(self) -> list[tuple[int, str]]:
        trackers = []
        for idx in range(openvr.k_unMaxTrackedDeviceCount):
            try:
                device_class = self.vr.getTrackedDeviceClass(idx)
                if device_class != openvr.TrackedDeviceClass_GenericTracker:
                    continue
                serial = self.vr.getStringTrackedDeviceProperty(idx, openvr.Prop_SerialNumber_String)
                trackers.append((idx, serial))
            except Exception:
                continue
        return trackers

    def _resolve_trackers(self):
        trackers = self._list_trackers()
        if len(trackers) < 2:
            print("[ERROR] Less than 2 Vive trackers found in SteamVR.")
            sys.exit(1)

        if self.print_debug:
            print("[INFO] Generic trackers discovered:")
            for idx, serial in trackers:
                print(f"    index={idx}, serial={serial}")

        tracker_map = {serial: idx for idx, serial in trackers}

        if self.left_serial is not None:
            if self.left_serial not in tracker_map:
                print(f"[ERROR] Left tracker serial not found: {self.left_serial}")
                sys.exit(1)
            self.left_index = tracker_map[self.left_serial]
            self.left_serial_resolved = self.left_serial

        if self.right_serial is not None:
            if self.right_serial not in tracker_map:
                print(f"[ERROR] Right tracker serial not found: {self.right_serial}")
                sys.exit(1)
            self.right_index = tracker_map[self.right_serial]
            self.right_serial_resolved = self.right_serial

        if self.left_index is None or self.right_index is None:
            trackers_sorted = sorted(trackers, key=lambda item: item[1])
            if self.left_index is None:
                self.left_index = trackers_sorted[0][0]
                self.left_serial_resolved = trackers_sorted[0][1]
            if self.right_index is None:
                candidate = trackers_sorted[1]
                if candidate[0] == self.left_index:
                    print("[ERROR] Tracker assignment conflict.")
                    sys.exit(1)
                self.right_index = candidate[0]
                self.right_serial_resolved = candidate[1]

        if self.left_index == self.right_index:
            print("[ERROR] Left and right tracker resolved to the same device.")
            sys.exit(1)

        print("[INFO] Tracker assignment:")
        print(f"    left : index={self.left_index}, serial={self.left_serial_resolved}")
        print(f"    right: index={self.right_index}, serial={self.right_serial_resolved}")

    def _get_pose_by_index(self, idx: int, serial: str) -> TrackerPose | None:
        self.vr.getDeviceToAbsoluteTrackingPose(
            openvr.TrackingUniverseRawAndUncalibrated,
            0.0,
            self.poses,
        )
        pose = self.poses[idx]
        if not pose.bPoseIsValid:
            return None

        m = pose.mDeviceToAbsoluteTracking
        t = np.eye(4, dtype=np.float64)
        t[:3, :3] = np.array(
            [
                [float(m[0][0]), float(m[0][1]), float(m[0][2])],
                [float(m[1][0]), float(m[1][1]), float(m[1][2])],
                [float(m[2][0]), float(m[2][1]), float(m[2][2])],
            ],
            dtype=np.float64,
        )
        t[:3, 3] = np.array([float(m[0][3]), float(m[1][3]), float(m[2][3])], dtype=np.float64)

        return TrackerPose(serial=serial, index=idx, transform_vr=t)

    def get_left_right_poses(self) -> tuple[TrackerPose | None, TrackerPose | None]:
        left_pose = self._get_pose_by_index(self.left_index, self.left_serial_resolved)
        right_pose = self._get_pose_by_index(self.right_index, self.right_serial_resolved)
        return left_pose, right_pose


# -----------------------------------------------------------------------------
# Scene
# -----------------------------------------------------------------------------

g1_cfg = G1_29DOF_CFG.replace(prim_path="{ENV_REGEX_NS}/Robot")


@configclass
class G1TeleopSceneCfg(InteractiveSceneCfg):
    ground = AssetBaseCfg(prim_path="/World/defaultGroundPlane", spawn=sim_utils.GroundPlaneCfg())
    dome_light = AssetBaseCfg(
        prim_path="/World/Light",
        spawn=sim_utils.DomeLightCfg(intensity=3000.0, color=(0.75, 0.75, 0.75)),
    )
    robot: ArticulationCfg = g1_cfg

    def __post_init__(self):
        if self.robot.spawn.articulation_props is not None:
            self.robot.spawn.articulation_props.fix_root_link = True


# -----------------------------------------------------------------------------
# Pink IK setup
# -----------------------------------------------------------------------------

def build_pink_controller(robot, sim_device: str) -> tuple[PinkIKController, LocalFrameTask, LocalFrameTask, list[int]]:
    all_joint_names = list(robot.data.joint_names)
    controlled_joint_indices = [all_joint_names.index(name) for name in CONTROLLED_JOINT_NAMES]

    left_task = LocalFrameTask(
        frame=PINK_LEFT_WRIST_FRAME,
        base_link_frame_name=PINK_BASE_FRAME,
        position_cost=8.0,
        orientation_cost=2.0,
        lm_damping=10.0,
        gain=0.5,
    )
    right_task = LocalFrameTask(
        frame=PINK_RIGHT_WRIST_FRAME,
        base_link_frame_name=PINK_BASE_FRAME,
        position_cost=8.0,
        orientation_cost=2.0,
        lm_damping=10.0,
        gain=0.5,
    )
    posture_task = NullSpacePostureTask(
        cost=0.5,
        lm_damping=1.0,
        controlled_frames=[PINK_LEFT_WRIST_FRAME, PINK_RIGHT_WRIST_FRAME],
        controlled_joints=[
            "left_shoulder_pitch_joint",
            "left_shoulder_roll_joint",
            "left_shoulder_yaw_joint",
            "right_shoulder_pitch_joint",
            "right_shoulder_roll_joint",
            "right_shoulder_yaw_joint",
            "waist_yaw_joint",
            "waist_pitch_joint",
            "waist_roll_joint",
        ],
        gain=0.3,
    )

    urdf_path = retrieve_file_path(
        f"{ISAACLAB_NUCLEUS_DIR}/Controllers/LocomanipulationAssets/"
        "unitree_g1_kinematics_asset/g1_29dof_with_hand_only_kinematics.urdf"
    )

    pink_cfg = PinkIKControllerCfg(
        urdf_path=urdf_path,
        mesh_path=None,
        num_hand_joints=0,
        variable_input_tasks=[left_task, right_task, posture_task],
        fixed_input_tasks=[],
        joint_names=CONTROLLED_JOINT_NAMES,
        all_joint_names=all_joint_names,
        articulation_name="robot",
        base_link_name="pelvis",
        show_ik_warnings=True,
        fail_on_joint_limit_violation=False,
        xr_enabled=False,
    )

    pink_ctrl = PinkIKController(
        cfg=pink_cfg,
        robot_cfg=g1_cfg,
        device=sim_device,
        controlled_joint_indices=controlled_joint_indices,
    )

    return pink_ctrl, left_task, right_task, controlled_joint_indices


# -----------------------------------------------------------------------------
# Teleop state
# -----------------------------------------------------------------------------

@dataclass
class CalibrationState:
    calibrated: bool = False
    left_tracker_neutral_robot: np.ndarray | None = None
    right_tracker_neutral_robot: np.ndarray | None = None
    left_wrist_neutral_base: np.ndarray | None = None
    right_wrist_neutral_base: np.ndarray | None = None


# -----------------------------------------------------------------------------
# Main simulation loop
# -----------------------------------------------------------------------------

def main():
    sim_cfg = sim_utils.SimulationCfg(device=args_cli.device)
    sim = SimulationContext(sim_cfg)
    sim.set_camera_view([2.5, -2.5, 2.0], [0.0, 0.0, 0.8])

    scene_cfg = G1TeleopSceneCfg(num_envs=1, env_spacing=2.0, replicate_physics=True)
    scene = InteractiveScene(scene_cfg)

    sim.reset()
    scene.reset()
    scene.update(sim.get_physics_dt())

    robot = scene["robot"]

    # Reset robot to default and hold there before teleop starts.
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

    pink_ctrl, left_task, right_task, controlled_joint_indices = build_pink_controller(robot, sim.device)

    left_mount = make_transform(
        euler_xyz_deg_to_rotmat(LEFT_TRACKER_MOUNT_EULER_XYZ_DEG),
        LEFT_TRACKER_MOUNT_OFFSET_M,
    )
    right_mount = make_transform(
        euler_xyz_deg_to_rotmat(RIGHT_TRACKER_MOUNT_EULER_XYZ_DEG),
        RIGHT_TRACKER_MOUNT_OFFSET_M,
    )

    tracker_reader = DualTrackerReader(
        left_serial=args_cli.left_tracker_serial,
        right_serial=args_cli.right_tracker_serial,
        print_debug=args_cli.print_debug,
    )

    calib = CalibrationState()

    print("[INFO] Setup complete.")
    print("[INFO] Keep both wrists still in the neutral pose for auto-calibration.")
    print("[INFO] Teleoperation will begin once both trackers are valid.")

    sim_dt = sim.get_physics_dt()
    last_invalid_print_time = 0.0

    try:
        while simulation_app.is_running():
            left_pose, right_pose = tracker_reader.get_left_right_poses()

            if left_pose is None or right_pose is None:
                now = time.time()
                if now - last_invalid_print_time > 1.0:
                    print("[WARN] Waiting for both tracker poses to become valid...")
                    last_invalid_print_time = now

                robot.set_joint_position_target(default_joint_pos)
                scene.write_data_to_sim()
                sim.step()
                scene.update(sim_dt)
                continue

            left_tracker_robot = convert_steamvr_transform_to_robot_frame(left_pose.transform_vr)
            right_tracker_robot = convert_steamvr_transform_to_robot_frame(right_pose.transform_vr)

            if not calib.calibrated:
                calib.left_tracker_neutral_robot = left_tracker_robot.copy()
                calib.right_tracker_neutral_robot = right_tracker_robot.copy()
                calib.left_wrist_neutral_base = pin_se3_to_transform(left_task.transform_target_to_base)
                calib.right_wrist_neutral_base = pin_se3_to_transform(right_task.transform_target_to_base)
                calib.calibrated = True

                print("[INFO] Auto-calibration completed.")
                if args_cli.print_debug:
                    print(f"[DEBUG] Left neutral tracker:\n{calib.left_tracker_neutral_robot}")
                    print(f"[DEBUG] Right neutral tracker:\n{calib.right_tracker_neutral_robot}")
                    print(f"[DEBUG] Left neutral wrist target:\n{calib.left_wrist_neutral_base}")
                    print(f"[DEBUG] Right neutral wrist target:\n{calib.right_wrist_neutral_base}")

            delta_left_tracker = invert_transform(calib.left_tracker_neutral_robot) @ left_tracker_robot
            delta_right_tracker = invert_transform(calib.right_tracker_neutral_robot) @ right_tracker_robot

            delta_left_wrist = apply_mount_correction(delta_left_tracker, left_mount)
            delta_right_wrist = apply_mount_correction(delta_right_tracker, right_mount)

            delta_left_wrist = scaled_delta_transform(
                delta_left_wrist,
                pos_scale=args_cli.pos_scale,
                keep_orientation=not args_cli.disable_orientation,
            )
            delta_right_wrist = scaled_delta_transform(
                delta_right_wrist,
                pos_scale=args_cli.pos_scale,
                keep_orientation=not args_cli.disable_orientation,
            )

            left_target_base = calib.left_wrist_neutral_base @ delta_left_wrist
            right_target_base = calib.right_wrist_neutral_base @ delta_right_wrist

            left_task.set_target(transform_to_pin_se3(left_target_base))
            right_task.set_target(transform_to_pin_se3(right_target_base))

            curr_joint_pos = robot.data.joint_pos[0].detach().cpu().numpy()
            q_des_ctrl = pink_ctrl.compute(curr_joint_pos=curr_joint_pos, dt=sim_dt)

            full_q_target = default_joint_pos.clone()
            full_q_target[0, controlled_joint_indices] = q_des_ctrl

            robot.set_joint_position_target(full_q_target)
            scene.write_data_to_sim()
            sim.step()
            scene.update(sim_dt)

    except KeyboardInterrupt:
        print("[INFO] User interrupted teleoperation.")

    finally:
        tracker_reader.shutdown()
        simulation_app.close()


if __name__ == "__main__":
    main()