# g1_teleop_bridge/g1_pink_bridge.py
from __future__ import annotations

import numpy as np
import pinocchio as pin
import torch

from isaaclab.controllers.pink_ik.local_frame_task import LocalFrameTask
from isaaclab.controllers.pink_ik.null_space_posture_task import NullSpacePostureTask
from isaaclab.controllers.pink_ik.pink_ik import PinkIKController
from isaaclab.controllers.pink_ik.pink_ik_cfg import PinkIKControllerCfg
from isaaclab.utils.assets import ISAACLAB_NUCLEUS_DIR, retrieve_file_path

from teleop_inputs.schemas import G1TeleopTarget


def pin_se3_to_transform(se3: pin.SE3) -> np.ndarray:
    T = np.eye(4, dtype=np.float64)
    T[:3, :3] = se3.rotation.copy()
    T[:3, 3] = se3.translation.copy()
    return T


def transform_to_pin_se3(T: np.ndarray) -> pin.SE3:
    return pin.SE3(T[:3, :3], T[:3, 3])


class G1PinkBridge:
    """G1 双臂 Pink IK 执行桥。

    职责:
    - 初始化 PinkIKController
    - 持有左右腕 task
    - 接收 G1TeleopTarget
    - 计算受控关节目标

    不负责:
    - 读设备
    - 人体标定
    - 手指映射
    """

    def __init__(
        self,
        controlled_joint_names: list[str],
        pink_base_frame: str,
        pink_left_wrist_frame: str,
        pink_right_wrist_frame: str,
        robot_cfg,
    ) -> None:
        self.controlled_joint_names = controlled_joint_names
        self.pink_base_frame = pink_base_frame
        self.pink_left_wrist_frame = pink_left_wrist_frame
        self.pink_right_wrist_frame = pink_right_wrist_frame
        self.robot_cfg = robot_cfg

        self.controller: PinkIKController | None = None
        self.left_task: LocalFrameTask | None = None
        self.right_task: LocalFrameTask | None = None
        self.controlled_joint_indices: list[int] | None = None

    def initialize(self, robot, sim_device: str) -> None:
        all_joint_names = list(robot.data.joint_names)
        controlled_joint_indices = [all_joint_names.index(name) for name in self.controlled_joint_names]

        self.left_task = LocalFrameTask(
            frame=self.pink_left_wrist_frame,
            base_link_frame_name=self.pink_base_frame,
            position_cost=8.0,
            orientation_cost=2.0,
            lm_damping=10.0,
            gain=0.5,
        )
        self.right_task = LocalFrameTask(
            frame=self.pink_right_wrist_frame,
            base_link_frame_name=self.pink_base_frame,
            position_cost=8.0,
            orientation_cost=2.0,
            lm_damping=10.0,
            gain=0.5,
        )
        posture_task = NullSpacePostureTask(
            cost=0.5,
            lm_damping=1.0,
            controlled_frames=[self.pink_left_wrist_frame, self.pink_right_wrist_frame],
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

        cfg = PinkIKControllerCfg(
            urdf_path=urdf_path,
            mesh_path=None,
            num_hand_joints=0,
            variable_input_tasks=[self.left_task, self.right_task, posture_task],
            fixed_input_tasks=[],
            joint_names=self.controlled_joint_names,
            all_joint_names=all_joint_names,
            articulation_name="robot",
            base_link_name="pelvis",
            show_ik_warnings=True,
            fail_on_joint_limit_violation=False,
            xr_enabled=False,
        )

        self.controller = PinkIKController(
            cfg=cfg,
            robot_cfg=self.robot_cfg,
            device=sim_device,
            controlled_joint_indices=controlled_joint_indices,
        )
        self.controlled_joint_indices = controlled_joint_indices

    def get_robot_neutral_targets(self) -> tuple[np.ndarray, np.ndarray]:
        if self.left_task is None or self.right_task is None:
            raise RuntimeError("Bridge not initialized.")

        left_T = pin_se3_to_transform(self.left_task.transform_target_to_base)
        right_T = pin_se3_to_transform(self.right_task.transform_target_to_base)
        return left_T, right_T

    def set_targets(self, target: G1TeleopTarget) -> None:
        if self.left_task is None or self.right_task is None:
            raise RuntimeError("Bridge not initialized.")
        if not target.valid:
            return

        self.left_task.set_target(transform_to_pin_se3(target.left_wrist_target_T_base))
        self.right_task.set_target(transform_to_pin_se3(target.right_wrist_target_T_base))

    def compute_arm_joint_targets(self, curr_joint_pos: np.ndarray, dt: float) -> torch.Tensor:
        if self.controller is None:
            raise RuntimeError("Bridge not initialized.")
        return self.controller.compute(curr_joint_pos=curr_joint_pos, dt=dt)

    def compose_full_joint_target(
        self,
        default_full_joint_target: torch.Tensor,
        arm_joint_target: torch.Tensor,
    ) -> torch.Tensor:
        if self.controlled_joint_indices is None:
            raise RuntimeError("Bridge not initialized.")

        full_target = default_full_joint_target.clone()
        full_target[0, self.controlled_joint_indices] = arm_joint_target
        return full_target