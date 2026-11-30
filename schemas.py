# teleop_inputs/schemas.py
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import numpy as np


def identity_transform() -> np.ndarray:
    return np.eye(4, dtype=np.float64)


@dataclass
class BimanualHumanFrame:
    """人体输入的最小统一表示。

    第一阶段只保留双腕位姿。
    后续可扩展:
    - left_fingers / right_fingers
    - session_cmd
    - head_pose
    """

    timestamp_ns: int = 0

    left_wrist_T: np.ndarray = field(default_factory=identity_transform)
    right_wrist_T: np.ndarray = field(default_factory=identity_transform)

    left_wrist_valid: bool = False
    right_wrist_valid: bool = False

    source_name: str = "unknown"

    def both_wrists_valid(self) -> bool:
        return self.left_wrist_valid and self.right_wrist_valid


@dataclass
class G1TeleopTarget:
    """重定向后的 G1 控制目标。

    第一阶段只保留左右腕在机器人 base/pelvis 坐标系下的目标位姿。
    """

    timestamp_ns: int = 0

    left_wrist_target_T_base: np.ndarray = field(default_factory=identity_transform)
    right_wrist_target_T_base: np.ndarray = field(default_factory=identity_transform)

    valid: bool = False


@dataclass
class CalibrationState:
    """人体侧中立位标定状态。"""

    is_calibrated: bool = False

    left_wrist_neutral_T: Optional[np.ndarray] = None
    right_wrist_neutral_T: Optional[np.ndarray] = None