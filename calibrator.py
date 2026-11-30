# teleop_inputs/calibrator.py
from __future__ import annotations

import numpy as np

from teleop_inputs.schemas import BimanualHumanFrame, CalibrationState


def invert_transform(T: np.ndarray) -> np.ndarray:
    R = T[:3, :3]
    p = T[:3, 3]
    T_inv = np.eye(4, dtype=np.float64)
    T_inv[:3, :3] = R.T
    T_inv[:3, 3] = -R.T @ p
    return T_inv


class WristCalibrator:
    """人体侧双腕中立位标定。

    输入:
    - 原始 tracker 世界位姿

    输出:
    - 相对 neutral 的双腕增量位姿

    注意:
    - 这里只处理“人侧”标定
    - 不做 SteamVR -> Robot 的映射
    """

    def __init__(self) -> None:
        self.state = CalibrationState()

    def is_calibrated(self) -> bool:
        return self.state.is_calibrated

    def reset(self) -> None:
        self.state = CalibrationState()

    def capture_neutral(self, frame: BimanualHumanFrame) -> None:
        if not frame.both_wrists_valid():
            raise RuntimeError("Cannot capture neutral pose: both wrists must be valid.")

        self.state.left_wrist_neutral_T = frame.left_wrist_T.copy()
        self.state.right_wrist_neutral_T = frame.right_wrist_T.copy()
        self.state.is_calibrated = True

    def apply(self, frame: BimanualHumanFrame) -> BimanualHumanFrame:
        """返回相对于 neutral 的双腕位姿。"""
        if not self.state.is_calibrated:
            return frame

        out = BimanualHumanFrame(
            timestamp_ns=frame.timestamp_ns,
            left_wrist_T=frame.left_wrist_T.copy(),
            right_wrist_T=frame.right_wrist_T.copy(),
            left_wrist_valid=frame.left_wrist_valid,
            right_wrist_valid=frame.right_wrist_valid,
            source_name=frame.source_name,
        )

        if frame.left_wrist_valid:
            out.left_wrist_T = invert_transform(self.state.left_wrist_neutral_T) @ frame.left_wrist_T
        if frame.right_wrist_valid:
            out.right_wrist_T = invert_transform(self.state.right_wrist_neutral_T) @ frame.right_wrist_T

        return out