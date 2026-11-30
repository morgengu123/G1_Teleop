# g1_teleop_bridge/g1_retargeters.py
from __future__ import annotations

import numpy as np

from teleop_inputs.schemas import BimanualHumanFrame, G1TeleopTarget


def make_transform(R: np.ndarray, p: np.ndarray) -> np.ndarray:
    T = np.eye(4, dtype=np.float64)
    T[:3, :3] = R
    T[:3, 3] = p
    return T


class G1WristRetargeter:
    """把人体双腕相对位姿映射为 G1 双腕目标位姿。

    当前版本假设:
    - 输入 frame.left/right_wrist_T 已经是“相对 neutral”的增量位姿
    - 机器人侧也会记录自己的 neutral wrist pose
    """

    def __init__(
        self,
        human_to_robot_rot: np.ndarray,
        position_scale: float = 1.0,
        use_orientation: bool = True,
    ) -> None:
        self.human_to_robot_rot = human_to_robot_rot
        self.position_scale = position_scale
        self.use_orientation = use_orientation

        self.left_robot_neutral_T_base: np.ndarray | None = None
        self.right_robot_neutral_T_base: np.ndarray | None = None

    def calibrate_robot_neutral(
        self,
        left_wrist_T_base: np.ndarray,
        right_wrist_T_base: np.ndarray,
    ) -> None:
        self.left_robot_neutral_T_base = left_wrist_T_base.copy()
        self.right_robot_neutral_T_base = right_wrist_T_base.copy()

    def is_ready(self) -> bool:
        return (
            self.left_robot_neutral_T_base is not None
            and self.right_robot_neutral_T_base is not None
        )

    def retarget(self, frame: BimanualHumanFrame) -> G1TeleopTarget:
        if not self.is_ready():
            raise RuntimeError("Robot neutral pose has not been calibrated.")

        target = G1TeleopTarget(timestamp_ns=frame.timestamp_ns, valid=False)

        if not frame.both_wrists_valid():
            return target

        left_delta = self._convert_human_delta_to_robot_delta(frame.left_wrist_T)
        right_delta = self._convert_human_delta_to_robot_delta(frame.right_wrist_T)

        target.left_wrist_target_T_base = self.left_robot_neutral_T_base @ left_delta
        target.right_wrist_target_T_base = self.right_robot_neutral_T_base @ right_delta
        target.valid = True
        return target

    def _convert_human_delta_to_robot_delta(self, human_delta_T: np.ndarray) -> np.ndarray:
        human_R = human_delta_T[:3, :3]
        human_p = human_delta_T[:3, 3]

        robot_delta_R = np.eye(3, dtype=np.float64)
        if self.use_orientation:
            robot_delta_R = self.human_to_robot_rot @ human_R

        robot_delta_p = self.human_to_robot_rot @ human_p
        robot_delta_p = robot_delta_p * self.position_scale

        return make_transform(robot_delta_R, robot_delta_p)