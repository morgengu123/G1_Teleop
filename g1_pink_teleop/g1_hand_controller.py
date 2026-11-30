from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping, Sequence

import numpy as np
import torch

# Canonical 12-DoF hand target order used by the RH56 mapper.
HAND_TARGET_NAMES = [
    "thumb_opposition",
    "thumb_cmc",
    "thumb_mcp",
    "thumb_dip",
    "index_proximal",
    "index_distal",
    "middle_proximal",
    "middle_distal",
    "ring_proximal",
    "ring_distal",
    "pinky_proximal",
    "pinky_distal",
]

LEFT_HAND_JOINT_NAMES = [
    "left_thumb_1_joint",
    "left_thumb_2_joint",
    "left_thumb_3_joint",
    "left_thumb_4_joint",
    "left_index_1_joint",
    "left_index_2_joint",
    "left_middle_1_joint",
    "left_middle_2_joint",
    "left_ring_1_joint",
    "left_ring_2_joint",
    "left_little_1_joint",
    "left_little_2_joint",
]

RIGHT_HAND_JOINT_NAMES = [
    "right_thumb_1_joint",
    "right_thumb_2_joint",
    "right_thumb_3_joint",
    "right_thumb_4_joint",
    "right_index_1_joint",
    "right_index_2_joint",
    "right_middle_1_joint",
    "right_middle_2_joint",
    "right_ring_1_joint",
    "right_ring_2_joint",
    "right_little_1_joint",
    "right_little_2_joint",
]

NUM_HAND_JOINTS = len(HAND_TARGET_NAMES)


@dataclass
class G1HandControllerConfig:
    clamp_to_joint_limits: bool = True
    left_scale: Sequence[float] = (1.0,) * NUM_HAND_JOINTS
    right_scale: Sequence[float] = (1.0,) * NUM_HAND_JOINTS
    left_offset: Sequence[float] = (0.0,) * NUM_HAND_JOINTS
    right_offset: Sequence[float] = (0.0,) * NUM_HAND_JOINTS


class G1HandController:
    """Writes 12-DoF hand targets into the G1 articulation joint target buffer.

    The controller assumes that the input target order matches `HAND_TARGET_NAMES`.
    It only handles G1 hand joints and stays independent from the upstream glove
    receiver or feature extractor.
    """

    def __init__(self, robot, config: G1HandControllerConfig | None = None):
        self.robot = robot
        self.config = config if config is not None else G1HandControllerConfig()

        all_joint_names = list(robot.data.joint_names)
        self.left_joint_indices = self._resolve_joint_indices(all_joint_names, LEFT_HAND_JOINT_NAMES)
        self.right_joint_indices = self._resolve_joint_indices(all_joint_names, RIGHT_HAND_JOINT_NAMES)

        self.left_scale = self._as_np_array(self.config.left_scale, "left_scale")
        self.right_scale = self._as_np_array(self.config.right_scale, "right_scale")
        self.left_offset = self._as_np_array(self.config.left_offset, "left_offset")
        self.right_offset = self._as_np_array(self.config.right_offset, "right_offset")

        self.left_lower_limits, self.left_upper_limits = self._get_joint_limits(self.left_joint_indices)
        self.right_lower_limits, self.right_upper_limits = self._get_joint_limits(self.right_joint_indices)

    def apply_to_full_target(
        self,
        full_target: torch.Tensor,
        left_targets: Sequence[float] | Mapping[str, float] | None = None,
        right_targets: Sequence[float] | Mapping[str, float] | None = None,
    ) -> torch.Tensor:
        """Apply left and/or right hand targets in-place to a full joint target tensor."""
        if left_targets is not None:
            left_tensor = self._prepare_targets(
                targets=left_targets,
                scale=self.left_scale,
                offset=self.left_offset,
                lower_limits=self.left_lower_limits,
                upper_limits=self.left_upper_limits,
                device=full_target.device,
                dtype=full_target.dtype,
            )
            full_target[0, self.left_joint_indices] = left_tensor

        if right_targets is not None:
            right_tensor = self._prepare_targets(
                targets=right_targets,
                scale=self.right_scale,
                offset=self.right_offset,
                lower_limits=self.right_lower_limits,
                upper_limits=self.right_upper_limits,
                device=full_target.device,
                dtype=full_target.dtype,
            )
            full_target[0, self.right_joint_indices] = right_tensor

        return full_target

    def left_targets_to_tensor(
        self,
        targets: Sequence[float] | Mapping[str, float],
        device: torch.device | str,
        dtype: torch.dtype = torch.float32,
    ) -> torch.Tensor:
        return self._prepare_targets(
            targets=targets,
            scale=self.left_scale,
            offset=self.left_offset,
            lower_limits=self.left_lower_limits,
            upper_limits=self.left_upper_limits,
            device=device,
            dtype=dtype,
        )

    def right_targets_to_tensor(
        self,
        targets: Sequence[float] | Mapping[str, float],
        device: torch.device | str,
        dtype: torch.dtype = torch.float32,
    ) -> torch.Tensor:
        return self._prepare_targets(
            targets=targets,
            scale=self.right_scale,
            offset=self.right_offset,
            lower_limits=self.right_lower_limits,
            upper_limits=self.right_upper_limits,
            device=device,
            dtype=dtype,
        )

    def get_joint_debug_info(self) -> dict[str, object]:
        return {
            "hand_target_names": list(HAND_TARGET_NAMES),
            "left_joint_names": list(LEFT_HAND_JOINT_NAMES),
            "right_joint_names": list(RIGHT_HAND_JOINT_NAMES),
            "left_joint_indices": list(self.left_joint_indices),
            "right_joint_indices": list(self.right_joint_indices),
        }

    @staticmethod
    def _resolve_joint_indices(all_joint_names: list[str], target_joint_names: list[str]) -> list[int]:
        missing = [name for name in target_joint_names if name not in all_joint_names]
        if missing:
            raise ValueError(
                "The following hand joints were not found in robot.data.joint_names:\n"
                + "\n".join(missing)
            )
        return [all_joint_names.index(name) for name in target_joint_names]

    @staticmethod
    def _as_np_array(values: Sequence[float], field_name: str) -> np.ndarray:
        arr = np.asarray(values, dtype=np.float32)
        if arr.shape != (NUM_HAND_JOINTS,):
            raise ValueError(
                f"{field_name} must have shape ({NUM_HAND_JOINTS},), got {arr.shape}"
            )
        return arr

    def _get_joint_limits(self, joint_indices: list[int]) -> tuple[np.ndarray | None, np.ndarray | None]:
        if not self.config.clamp_to_joint_limits:
            return None, None

        if not hasattr(self.robot.data, "soft_joint_pos_limits"):
            return None, None

        joint_limits = self.robot.data.soft_joint_pos_limits
        if joint_limits is None:
            return None, None

        lower = joint_limits[0, joint_indices, 0].detach().cpu().numpy().astype(np.float32)
        upper = joint_limits[0, joint_indices, 1].detach().cpu().numpy().astype(np.float32)
        return lower, upper

    def _prepare_targets(
        self,
        targets: Sequence[float] | Mapping[str, float],
        scale: np.ndarray,
        offset: np.ndarray,
        lower_limits: np.ndarray | None,
        upper_limits: np.ndarray | None,
        device: torch.device | str,
        dtype: torch.dtype,
    ) -> torch.Tensor:
        values = self._coerce_targets(targets)
        values = values * scale + offset

        if lower_limits is not None and upper_limits is not None:
            values = np.clip(values, lower_limits, upper_limits)

        return torch.tensor(values, device=device, dtype=dtype)

    @staticmethod
    def _coerce_targets(targets: Sequence[float] | Mapping[str, float]) -> np.ndarray:
        if isinstance(targets, Mapping):
            values = [float(targets[name]) for name in HAND_TARGET_NAMES]
            return np.asarray(values, dtype=np.float32)

        arr = np.asarray(targets, dtype=np.float32)
        if arr.shape != (NUM_HAND_JOINTS,):
            raise ValueError(
                f"Hand targets must have shape ({NUM_HAND_JOINTS},), got {arr.shape}"
            )
        return arr


def build_g1_hand_controller(
    robot,
    config: G1HandControllerConfig | None = None,
) -> G1HandController:
    return G1HandController(robot=robot, config=config)

