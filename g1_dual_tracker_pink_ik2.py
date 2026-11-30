import argparse
import sys
import time

import numpy as np
import openvr
import pinocchio as pin
import torch
from scipy.spatial.transform import Rotation as R

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description="G1 Dual Vive Tracker Teleop with Pink IK (Isaac Lab 2.3 / Isaac Sim 5.1)")
parser.add_argument("--left-tracker-serial", type=str, default=None)
parser.add_argument("--right-tracker-serial", type=str, default=None)
parser.add_argument("--pos-scale", type=float, default=1.0)
parser.add_argument("--disable-orientation", action="store_true")
parser.add_argument("--debug", action="store_true")
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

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


VR_TO_ROBOT_ROT = np.array(
    [
        [0.0, 0.0, -1.0],
        [-1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
    ],
    dtype=np.float64,
)

LEFT_TRACKER_MOUNT_EULER_XYZ_DEG = np.array([0.0, 0.0, 0.0], dtype=np.float64)
RIGHT_TRACKER_MOUNT_EULER_XYZ_DEG = np.array([0.0, 0.0, 0.0], dtype=np.float64)
LEFT_TRACKER_MOUNT_OFFSET_M = np.array([0.0, 0.0, 0.0], dtype=np.float64)
RIGHT_TRACKER_MOUNT_OFFSET_M = np.array([0.0, 0.0, 0.0], dtype=np.float64)

PINK_BASE_FRAME = "g1_29dof_with_hand_rev_1_0_pelvis"
PINK_LEFT_WRIST_FRAME = "g1_29dof_with_hand_rev_1_0_left_wrist_yaw_link"
PINK_RIGHT_WRIST_FRAME = "g1_29dof_with_hand_rev_1_0_right_wrist_yaw_link"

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


def euler_xyz_deg_to_rotmat(euler_deg: np.ndarray) -> np.ndarray:
    return R.from_euler("xyz", euler_deg, degrees=True).as_matrix()


def transform_to_pin_se3(t: np.ndarray) -> pin.SE3:
    return pin.SE3(t[:3, :3], t[:3, 3])


def pin_se3_to_transform(se3: pin.SE3) -> np.ndarray:
    return make_transform(se3.rotation.copy(), se3.translation.copy())


def convert_steamvr_to_robot_frame(t_vr: np.ndarray) -> np.ndarray:
    r_vr = t_vr[:3, :3]
    p_vr = t_vr[:3, 3]
    h = VR_TO_ROBOT_ROT
    r_robot = h @ r_vr @ h.T
    p_robot = h @ p_vr
    return make_transform(r_robot, p_robot)


def apply_mount(delta: np.ndarray, mount: np.ndarray) -> np.ndarray:
    return invert_transform(mount) @ delta @ mount


def scaled_delta(delta: np.ndarray, pos_scale: float, use_orientation: bool) -> np.ndarray:
    out = np.eye(4, dtype=np.float64)
    if use_orientation:
        out[:3, :3] = delta[:3, :3]
    out[:3, 3] = delta[:3, 3] * pos_scale
    return out


class DualOpenVRTrackers:
    def __init__(self, left_serial: str | None, right_serial: str | None, debug: bool = False):
        self.left_serial = left_serial
        self.right_serial = right_serial
        self.debug = debug

        try:
            self.vr = openvr.init(openvr.VRApplication_Other)
        except Exception as e:
            raise RuntimeError(f"无法连接 SteamVR: {e}") from e

        self.poses = (openvr.TrackedDevicePose_t * openvr.k_unMaxTrackedDeviceCount)()

        self.left_index = None
        self.right_index = None
        self.left_serial_resolved = None
        self.right_serial_resolved = None

        self._resolve()

    def shutdown(self):
        try:
            openvr.shutdown()
        except Exception:
            pass

    def _list_trackers(self) -> list[tuple[int, str]]:
        trackers = []
        for i in range(openvr.k_unMaxTrackedDeviceCount):
            try:
                if self.vr.getTrackedDeviceClass(i) != openvr.TrackedDeviceClass_GenericTracker:
                    continue
                serial = self.vr.getStringTrackedDeviceProperty(i, openvr.Prop_SerialNumber_String)
                trackers.append((i, serial))
            except Exception:
                continue
        trackers.sort(key=lambda x: x[1])
        return trackers

    def _resolve(self):
        trackers = self._list_trackers()
        if len(trackers) < 2:
            raise RuntimeError("未检测到至少两个 Vive Tracker（GenericTracker）。")

        if self.debug:
            print("[OpenVR] Detected trackers:")
            for idx, serial in trackers:
                print(f"  index={idx}, serial={serial}")

        serial_to_index = {serial: idx for idx, serial in trackers}

        if self.left_serial is not None:
            if self.left_serial not in serial_to_index:
                raise RuntimeError(f"未找到左 tracker 序列号: {self.left_serial}")
            self.left_index = serial_to_index[self.left_serial]
            self.left_serial_resolved = self.left_serial
        else:
            self.left_index, self.left_serial_resolved = trackers[0]

        if self.right_serial is not None:
            if self.right_serial not in serial_to_index:
                raise RuntimeError(f"未找到右 tracker 序列号: {self.right_serial}")
            self.right_index = serial_to_index[self.right_serial]
            self.right_serial_resolved = self.right_serial
        else:
            candidates = [t for t in trackers if t[0] != self.left_index]
            self.right_index, self.right_serial_resolved = candidates[0]

        if self.left_index == self.right_index:
            raise RuntimeError("左右 tracker 解析到了同一个设备。")

        print("[OpenVR] Tracker assignment:")
        print(f"  left : index={self.left_index}, serial={self.left_serial_resolved}")
        print(f"  right: index={self.right_index}, serial={self.right_serial_resolved}")

    def _read_transform(self, index: int) -> tuple[np.ndarray, bool]:
        pose = self.poses[index]
        if not pose.bPoseIsValid:
            return np.eye(4, dtype=np.float64), False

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
        return t, True

    def poll(self) -> tuple[tuple[np.ndarray, bool], tuple[np.ndarray, bool]]:
        self.vr.getDeviceToAbsoluteTrackingPose(openvr.TrackingUniverseRawAndUncalibrated, 0.0, self.poses)
        left = self._read_transform(self.left_index)
        right = self._read_transform(self.right_index)
        return left, right


g1_cfg = G1_29DOF_CFG.replace(
    prim_path="{ENV_REGEX_NS}/Robot",
    init_state=ArticulationCfg.InitialStateCfg(pos=(0.0, 0.0, 0.76), rot=(1.0, 0.0, 0.0, 0.0)),
)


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
        if self.robot.spawn.rigid_props is not None:
            self.robot.spawn.rigid_props.disable_gravity = True


def build_pink(robot, sim_device: str):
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

    left_neutral = pin_se3_to_transform(left_task.transform_target_to_base)
    right_neutral = pin_se3_to_transform(right_task.transform_target_to_base)

    return pink_ctrl, left_task, right_task, controlled_joint_indices, left_neutral, right_neutral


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

    pink_ctrl, left_task, right_task, controlled_joint_indices, left_wrist0_base, right_wrist0_base = build_pink(
        robot, sim.device
    )

    left_mount = make_transform(euler_xyz_deg_to_rotmat(LEFT_TRACKER_MOUNT_EULER_XYZ_DEG), LEFT_TRACKER_MOUNT_OFFSET_M)
    right_mount = make_transform(
        euler_xyz_deg_to_rotmat(RIGHT_TRACKER_MOUNT_EULER_XYZ_DEG), RIGHT_TRACKER_MOUNT_OFFSET_M
    )

    trackers = DualOpenVRTrackers(
        left_serial=args_cli.left_tracker_serial,
        right_serial=args_cli.right_tracker_serial,
        debug=args_cli.debug,
    )

    calibrated = False
    left_tracker0_robot = None
    right_tracker0_robot = None

    sim_dt = sim.get_physics_dt()
    last_wait_print = 0.0

    print("[INFO] Teleop running. Keep both trackers steady for initial auto-calibration.")

    try:
        while simulation_app.is_running():
            (left_T_vr, left_valid), (right_T_vr, right_valid) = trackers.poll()

            if not (left_valid and right_valid):
                now = time.time()
                if now - last_wait_print > 1.0:
                    print("[WARN] Waiting for both tracker poses to become valid...")
                    last_wait_print = now

                robot.set_joint_position_target(default_joint_pos)
                scene.write_data_to_sim()
                sim.step()
                scene.update(sim_dt)
                continue

            left_T_robot = convert_steamvr_to_robot_frame(left_T_vr)
            right_T_robot = convert_steamvr_to_robot_frame(right_T_vr)

            if not calibrated:
                left_tracker0_robot = left_T_robot.copy()
                right_tracker0_robot = right_T_robot.copy()
                calibrated = True
                print("[INFO] Auto-calibration completed.")
                if args_cli.debug:
                    print("[DEBUG] left_tracker0_robot:\n", left_tracker0_robot)
                    print("[DEBUG] right_tracker0_robot:\n", right_tracker0_robot)
                    print("[DEBUG] left_wrist0_base:\n", left_wrist0_base)
                    print("[DEBUG] right_wrist0_base:\n", right_wrist0_base)

            left_delta = invert_transform(left_tracker0_robot) @ left_T_robot
            right_delta = invert_transform(right_tracker0_robot) @ right_T_robot

            left_delta = apply_mount(left_delta, left_mount)
            right_delta = apply_mount(right_delta, right_mount)

            left_delta = scaled_delta(left_delta, args_cli.pos_scale, not args_cli.disable_orientation)
            right_delta = scaled_delta(right_delta, args_cli.pos_scale, not args_cli.disable_orientation)

            left_target = left_wrist0_base @ left_delta
            right_target = right_wrist0_base @ right_delta

            left_task.set_target(transform_to_pin_se3(left_target))
            right_task.set_target(transform_to_pin_se3(right_target))

            curr_joint_pos = robot.data.joint_pos[0].detach().cpu().numpy()
            arm_joint_targets = pink_ctrl.compute(curr_joint_pos=curr_joint_pos, dt=sim_dt)

            full_target = default_joint_pos.clone()
            full_target[0, controlled_joint_indices] = arm_joint_targets

            robot.set_joint_position_target(full_target)
            scene.write_data_to_sim()
            sim.step()
            scene.update(sim_dt)

    except KeyboardInterrupt:
        print("[INFO] User interrupted teleoperation.")

    finally:
        trackers.shutdown()
        simulation_app.close()


if __name__ == "__main__":
    main()