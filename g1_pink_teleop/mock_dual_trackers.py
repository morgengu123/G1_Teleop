# scripts/teleop/g1_pink_teleop/mock_dual_trackers.py
from __future__ import annotations

import math
import time
import numpy as np

def make_transform(rot: np.ndarray, trans: np.ndarray) -> np.ndarray:
    t = np.eye(4, dtype=np.float64)
    t[:3, :3] = rot
    t[:3, 3] = trans
    return t

def rot_x(angle: float) -> np.ndarray:
    c, s = math.cos(angle), math.sin(angle)
    return np.array(
        [
            [1.0, 0.0, 0.0],
            [0.0, c, -s],
            [0.0, s, c],
        ],
        dtype=np.float64,
    )

def rot_y(angle: float) -> np.ndarray:
    c, s = math.cos(angle), math.sin(angle)
    return np.array(
        [
            [c, 0.0, s],
            [0.0, 1.0, 0.0],
            [-s, 0.0, c],
        ],
        dtype=np.float64,
    )

def rot_z(angle: float) -> np.ndarray:
    c, s = math.cos(angle), math.sin(angle)
    return np.array(
        [
            [c, -s, 0.0],
            [s, c, 0.0],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )

class MockDualTrackers:
    """模拟双手腕 tracker 输入。

    与 DualOpenVRTrackers 保持相同 poll 接口，方便直接替换。
    输出的是“SteamVR 世界系下的 4x4 位姿”，后续仍走你现有的
    convert_steamvr_to_robot_frame / calibrator / Pink IK 流程。
    """

    def __init__(
        self,
        motion_mode: str = "circle",
        translation_scale: float = 0.10,
        orientation_scale_deg: float = 20.0,
        frequency_hz: float = 0.20,
        debug: bool = False,
    ) -> None:
        self.motion_mode = motion_mode
        self.translation_scale = float(translation_scale)
        self.orientation_scale_deg = float(orientation_scale_deg)
        self.frequency_hz = float(frequency_hz)
        self.debug = debug

        self.start_time = time.perf_counter()

        # 给左右手一个静态中立位，单位米
        # 这里是“模拟的 SteamVR 世界系”位置
        self.left_neutral_pos = np.array([-0.20, 1.10, -0.35], dtype=np.float64)
        self.right_neutral_pos = np.array([0.20, 1.10, -0.35], dtype=np.float64)

        if self.debug:
            print(
                f"[MockDualTrackers] mode={self.motion_mode}, "
                f"translation_scale={self.translation_scale}, "
                f"orientation_scale_deg={self.orientation_scale_deg}, "
                f"frequency_hz={self.frequency_hz}"
            )

    def shutdown(self) -> None:
        pass

    def poll(self) -> tuple[tuple[np.ndarray, bool], tuple[np.ndarray, bool]]:
        t = time.perf_counter() - self.start_time

        left_T = self._make_left_pose(t)
        right_T = self._make_right_pose(t)

        return (left_T, True), (right_T, True)

    def _make_left_pose(self, t: float) -> np.ndarray:
        return self._make_pose(
            t=t,
            neutral_pos=self.left_neutral_pos,
            side_sign=-1.0,
        )

    def _make_right_pose(self, t: float) -> np.ndarray:
        return self._make_pose(
            t=t,
            neutral_pos=self.right_neutral_pos,
            side_sign=1.0,
        )

    def _make_pose(self, t: float, neutral_pos: np.ndarray, side_sign: float) -> np.ndarray:
        w = 2.0 * math.pi * self.frequency_hz
        a = self.translation_scale
        ang = math.radians(self.orientation_scale_deg)

        if self.motion_mode == "circle":
            dp = np.array(
                [
                    side_sign * 0.4 * a * math.cos(w * t),
                    0.6 * a * math.sin(w * t),
                    1.0 * a * math.sin(w * t + side_sign * 0.5),
                ],
                dtype=np.float64,
            )
            r = rot_z(side_sign * 0.4 * ang * math.sin(w * t)) @ rot_x(0.6 * ang * math.sin(w * t + 0.3))

        elif self.motion_mode == "figure8":
            dp = np.array(
                [
                    side_sign * 0.5 * a * math.sin(w * t),
                    0.4 * a * math.sin(2.0 * w * t),
                    0.8 * a * math.cos(w * t),
                ],
                dtype=np.float64,
            )
            r = rot_y(side_sign * 0.5 * ang * math.sin(w * t)) @ rot_x(0.5 * ang * math.sin(2.0 * w * t))

        elif self.motion_mode == "reach":
            phase = 0.5 * (1.0 + math.sin(w * t))
            dp = np.array(
                [
                    0.0,
                    0.1 * a * math.sin(w * t),
                    a * phase,
                ],
                dtype=np.float64,
            )
            r = rot_y(side_sign * 0.3 * ang * phase)

        else:
            # fallback: 小幅抖动
            dp = np.array(
                [
                    0.2 * a * math.sin(1.7 * w * t + side_sign),
                    0.2 * a * math.sin(1.3 * w * t),
                    0.2 * a * math.cos(1.1 * w * t),
                ],
                dtype=np.float64,
            )
            r = np.eye(3, dtype=np.float64)

        pos = neutral_pos + dp
        return make_transform(r, pos)
