# scripts/teleop/g1_pink_teleop/g1_pink.py
from __future__ import annotations

from pathlib import Path

import eigenpy
import numpy as np
import pinocchio as pin

from isaaclab.controllers.pink_ik.local_frame_task import LocalFrameTask
from isaaclab.controllers.pink_ik.null_space_posture_task import NullSpacePostureTask
from isaaclab.controllers.pink_ik.pink_ik import PinkIKController
from isaaclab.controllers.pink_ik.pink_ik_cfg import PinkIKControllerCfg

from .math_utils import make_transform

# -----------------------------------------------------------------------------
# Local asset paths
# -----------------------------------------------------------------------------

G1_LOCAL_DIR = Path("~/Isaaclab/IsaacLab/scripts/teleop/assets").expanduser()

# 改成你本地真实 URDF 文件名
G1_LOCAL_URDF = G1_LOCAL_DIR / "g1_29dof_rev_1_0_with_inspire_hand_FTP.urdf"

# mesh_path 给到描述根目录即可，让 URDF 内的 meshes/ 相对路径可解析
G1_LOCAL_MESH_DIR = G1_LOCAL_DIR

if not G1_LOCAL_URDF.is_file():
    raise FileNotFoundError(f"Local G1 URDF not found: {G1_LOCAL_URDF}")

# -----------------------------------------------------------------------------
# Pink frame names
# Confirmed from your local URDF grep
# -----------------------------------------------------------------------------

PINK_BASE_FRAME = "pelvis"
PINK_LEFT_WRIST_FRAME = "left_wrist_yaw_link"
PINK_RIGHT_WRIST_FRAME = "right_wrist_yaw_link"

# -----------------------------------------------------------------------------
# Controlled joints
# These names must match both:
# 1) local URDF joint names
# 2) IsaacLab robot.data.joint_names
# -----------------------------------------------------------------------------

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
#    "waist_yaw_joint",
#    "waist_pitch_joint",
#    "waist_roll_joint",
]

def transform_to_pin_se3(t: np.ndarray) -> pin.SE3:
    return pin.SE3(t[:3, :3], t[:3, 3])

def pin_se3_to_transform(se3: pin.SE3) -> np.ndarray:
    return make_transform(se3.rotation.copy(), se3.translation.copy())

def build_pink_controller(robot, sim_device: str, robot_cfg):
    all_joint_names = list(robot.data.joint_names)

    missing_joints = [name for name in CONTROLLED_JOINT_NAMES if name not in all_joint_names]
    if missing_joints:
        raise ValueError(
            "The following controlled joints were not found in robot.data.joint_names:\n"
            + "\n".join(missing_joints)
        )

    controlled_joint_indices = [all_joint_names.index(name) for name in CONTROLLED_JOINT_NAMES]

    left_task = LocalFrameTask(
        frame=PINK_LEFT_WRIST_FRAME,
        base_link_frame_name=PINK_BASE_FRAME,
#        position_cost=8.0,
#        orientation_cost=2.0,
#        lm_damping=10.0,
#        gain=0.5,
        position_cost=8.0,
        orientation_cost=2.0,
        lm_damping=2.0,
        gain=0.5,
    )
    right_task = LocalFrameTask(
        frame=PINK_RIGHT_WRIST_FRAME,
        base_link_frame_name=PINK_BASE_FRAME,
#        position_cost=8.0,
#        orientation_cost=2.0,
#        lm_damping=10.0,
#        gain=0.5,
        position_cost=8.0,
        orientation_cost=2.0,
        lm_damping=2.0,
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
#            "waist_yaw_joint",
#            "waist_pitch_joint",
#            "waist_roll_joint",
        ],
        gain=0.3,
    )

    pink_cfg = PinkIKControllerCfg(
        urdf_path=str(G1_LOCAL_URDF),
        mesh_path=str(G1_LOCAL_MESH_DIR),
        num_hand_joints=0,
        variable_input_tasks=[left_task, right_task, posture_task],
        fixed_input_tasks=[],
        joint_names=CONTROLLED_JOINT_NAMES,
        all_joint_names=all_joint_names,
        articulation_name="robot",
        base_link_name=PINK_BASE_FRAME,
        show_ik_warnings=True,
        fail_on_joint_limit_violation=False,
        xr_enabled=False,
    )

    pink_ctrl = PinkIKController(
        cfg=pink_cfg,
        robot_cfg=robot_cfg,
        device=sim_device,
        controlled_joint_indices=controlled_joint_indices,
    )

    vl_ctrl = np.array(pink_ctrl.pink_configuration.model.velocityLimit, dtype=np.float64)
    print("[PINK] controlled velocityLimit min/max:", float(vl_ctrl.min()), float(vl_ctrl.max()))

    # IMPORTANT:
    # configclass may deepcopy task objects.
    # The controller really uses the task instances stored in pink_ctrl.cfg.variable_input_tasks.
    controller_left_task = pink_ctrl.cfg.variable_input_tasks[0]
    controller_right_task = pink_ctrl.cfg.variable_input_tasks[1]

    print("[PINK] left task same object:", left_task is controller_left_task)
    print("[PINK] right task same object:", right_task is controller_right_task)

    left_neutral_se3 = pink_ctrl.pink_configuration.get_transform(PINK_LEFT_WRIST_FRAME, PINK_BASE_FRAME)
    right_neutral_se3 = pink_ctrl.pink_configuration.get_transform(PINK_RIGHT_WRIST_FRAME, PINK_BASE_FRAME)

    left_wrist0_base = pin_se3_to_transform(left_neutral_se3)
    right_wrist0_base = pin_se3_to_transform(right_neutral_se3)

    return (
        pink_ctrl,
        controller_left_task,
        controller_right_task,
        controlled_joint_indices,
        left_wrist0_base,
        right_wrist0_base,
    )
