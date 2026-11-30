from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, Mapping, Optional

import numpy as np

from stretchsense_kinematic_receiver import HandKinematicFrame, Quat


FEATURE_NAMES = (
    "thumb_cmc_flex",
    "thumb_mcp_flex",
    "thumb_dip_flex",
    "thumb_opposition",
    "index_proximal_flex",
    "index_distal_flex",
    "middle_proximal_flex",
    "middle_distal_flex",
    "ring_proximal_flex",
    "ring_distal_flex",
    "pinky_proximal_flex",
    "pinky_distal_flex",
)


def _quat_to_np(q: Quat) -> np.ndarray:
    arr = np.array([q.x, q.y, q.z, q.w], dtype=np.float64)
    norm = np.linalg.norm(arr)
    if norm < 1e-12:
        return np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float64)
    return arr / norm


def _quat_conjugate(q: np.ndarray) -> np.ndarray:
    return np.array([-q[0], -q[1], -q[2], q[3]], dtype=np.float64)


def _quat_multiply(q1: np.ndarray, q2: np.ndarray) -> np.ndarray:
    x1, y1, z1, w1 = q1
    x2, y2, z2, w2 = q2
    return np.array(
        [
            w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
            w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
            w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
            w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
        ],
        dtype=np.float64,
    )


def _quat_inverse(q: np.ndarray) -> np.ndarray:
    denom = float(np.dot(q, q))
    if denom < 1e-12:
        return np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float64)
    return _quat_conjugate(q) / denom


def _quat_to_rotvec_deg(q: np.ndarray) -> np.ndarray:
    q = q / max(np.linalg.norm(q), 1e-12)
    xyz = q[:3]
    w = float(np.clip(q[3], -1.0, 1.0))
    sin_half = float(np.linalg.norm(xyz))
    if sin_half < 1e-12:
        return np.zeros(3, dtype=np.float64)
    axis = xyz / sin_half
    angle = 2.0 * math.atan2(sin_half, w)
    return axis * math.degrees(angle)


def _relative_rotvec_deg(reference: np.ndarray, current: np.ndarray) -> np.ndarray:
    delta = _quat_multiply(_quat_inverse(reference), current)
    if delta[3] < 0.0:
        delta = -delta
    return _quat_to_rotvec_deg(delta)


@dataclass
class RH56RawFeatures:
    values: Dict[str, float]
    handedness: str
    serial_number: str
    glove_type: str
    header_time: int

    def as_dict(self) -> Dict[str, float]:
        return dict(self.values)


@dataclass
class RH56Features:
    values: Dict[str, float]
    handedness: str
    serial_number: str
    glove_type: str
    header_time: int

    def as_dict(self) -> Dict[str, float]:
        return dict(self.values)


@dataclass
class StretchSenseFeatureExtractorConfig:
    pip_weight: float = 0.55
    dip_weight: float = 0.45
    thumb_tip_weight: float = 0.15
    thumb_opposition_tip_weight: float = 0.65
    thumb_opposition_axis: tuple[float, float, float] = (0.0, 1.0, 0.0)
    default_closed_values: Dict[str, float] = field(
        default_factory=lambda: {
            "thumb_cmc_flex": 35.0,
            "thumb_mcp_flex": 55.0,
            "thumb_dip_flex": 65.0,
            "thumb_opposition": 0.035,
            "index_proximal_flex": 75.0,
            "index_distal_flex": 95.0,
            "middle_proximal_flex": 80.0,
            "middle_distal_flex": 100.0,
            "ring_proximal_flex": 80.0,
            "ring_distal_flex": 100.0,
            "pinky_proximal_flex": 85.0,
            "pinky_distal_flex": 105.0,
        }
    )


class StretchSenseFeatureExtractor:
    """Extract RH56DFTP-friendly finger features from StretchSense local joint orientations.

    The receiver exposes local joint transforms. For teleoperation, it is usually
    more stable to convert those local quaternions into normalized curl features
    than to treat them as robot joint targets directly.
    """

    def __init__(self, config: Optional[StretchSenseFeatureExtractorConfig] = None) -> None:
        self.config = config if config is not None else StretchSenseFeatureExtractorConfig()
        self._open_reference_quats: Dict[str, np.ndarray] = {}
        self._open_reference_thumb_pinch_distance: Optional[float] = None
        self._closed_reference_values: Optional[Dict[str, float]] = None

    def capture_open_reference(self, frame: HandKinematicFrame) -> None:
        joints = self._joint_lookup(frame)
        self._open_reference_quats = {
            name: _quat_to_np(joint.orientation)
            for name, joint in joints.items()
        }
        self._open_reference_thumb_pinch_distance = self._thumb_pinch_distance(joints)

    def capture_closed_reference(self, frame: HandKinematicFrame) -> None:
        raw = self.extract_raw(frame)
        self._closed_reference_values = raw.as_dict()

    def clear_calibration(self) -> None:
        self._open_reference_quats.clear()
        self._open_reference_thumb_pinch_distance = None
        self._closed_reference_values = None

    def has_open_reference(self) -> bool:
        return bool(self._open_reference_quats)

    def has_closed_reference(self) -> bool:
        return self._closed_reference_values is not None

    def extract_raw(self, frame: HandKinematicFrame) -> RH56RawFeatures:
        joints = self._joint_lookup(frame)
        hand_name = frame.handedness_name()

        values = {
            "thumb_cmc_flex": self._joint_angle_deg(joints, "thumb_cmc"),
            "thumb_mcp_flex": self._joint_angle_deg(joints, "thumb_mcp"),
            "thumb_dip_flex": self._weighted_sum(
                self._joint_angle_deg(joints, "thumb_dip"),
                self._joint_angle_deg(joints, "thumb_tip"),
                1.0 - self.config.thumb_tip_weight,
                self.config.thumb_tip_weight,
            ),
            "thumb_opposition": self._thumb_opposition_distance(joints),
            "index_proximal_flex": self._joint_angle_deg(joints, "index_mcp"),
            "index_distal_flex": self._finger_distal_flex(joints, "index"),
            "middle_proximal_flex": self._joint_angle_deg(joints, "middle_mcp"),
            "middle_distal_flex": self._finger_distal_flex(joints, "middle"),
            "ring_proximal_flex": self._joint_angle_deg(joints, "ring_mcp"),
            "ring_distal_flex": self._finger_distal_flex(joints, "ring"),
            "pinky_proximal_flex": self._joint_angle_deg(joints, "pinky_mcp"),
            "pinky_distal_flex": self._finger_distal_flex(joints, "pinky"),
        }

        return RH56RawFeatures(
            values=values,
            handedness=hand_name,
            serial_number=frame.header.serial_number,
            glove_type=frame.header.glove_type,
            header_time=frame.header.time,
        )

    def extract(self, frame: HandKinematicFrame) -> RH56Features:
        raw = self.extract_raw(frame)
        closed_values = self._closed_reference_values or self.config.default_closed_values

        normalized: Dict[str, float] = {}
        for name in FEATURE_NAMES:
            raw_value = float(raw.values[name])
            closed_value = float(closed_values.get(name, self.config.default_closed_values[name]))
            if closed_value <= 1e-6:
                normalized[name] = 0.0
            else:
                normalized[name] = float(np.clip(raw_value / closed_value, 0.0, 1.0))

        return RH56Features(
            values=normalized,
            handedness=raw.handedness,
            serial_number=raw.serial_number,
            glove_type=raw.glove_type,
            header_time=raw.header_time,
        )

    def _joint_lookup(self, frame: HandKinematicFrame):
        joint_map = {joint.name: joint for joint in frame.joints}
        required = {
            "thumb_cmc",
            "thumb_mcp",
            "thumb_dip",
            "thumb_tip",
            "index_mcp",
            "index_pip",
            "index_dip",
            "index_tip",
            "middle_mcp",
            "middle_pip",
            "middle_dip",
            "middle_tip",
            "ring_mcp",
            "ring_pip",
            "ring_dip",
            "pinky_mcp",
            "pinky_pip",
            "pinky_dip",
        }
        missing = sorted(required - set(joint_map.keys()))
        if missing:
            raise KeyError(f"Missing StretchSense joints: {missing}")
        return joint_map

    def _joint_angle_deg(self, joint_map: Mapping[str, object], joint_name: str) -> float:
        rotvec = self._joint_rotvec_deg(joint_map, joint_name)
        return float(np.linalg.norm(rotvec))

    def _joint_axis_deg(
        self,
        joint_map: Mapping[str, object],
        joint_name: str,
        axis: tuple[float, float, float],
    ) -> float:
        rotvec = self._joint_rotvec_deg(joint_map, joint_name)
        axis_np = np.array(axis, dtype=np.float64)
        axis_norm = np.linalg.norm(axis_np)
        if axis_norm < 1e-12:
            return 0.0
        axis_np = axis_np / axis_norm
        return float(np.dot(rotvec, axis_np))

    def _joint_rotvec_deg(self, joint_map: Mapping[str, object], joint_name: str) -> np.ndarray:
        current = _quat_to_np(joint_map[joint_name].orientation)
        reference = self._open_reference_quats.get(joint_name)
        if reference is None:
            reference = np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float64)
        return _relative_rotvec_deg(reference, current)

    def _thumb_opposition_distance(self, joint_map: Mapping[str, object]) -> float:
        open_distance = self._open_reference_thumb_pinch_distance
        if open_distance is None:
            open_distance = self._thumb_pinch_distance(joint_map)
        current_distance = self._thumb_pinch_distance(joint_map)
        return max(0.0, open_distance - current_distance)

    def _thumb_pinch_distance(self, joint_map: Mapping[str, object]) -> float:
        thumb_tip = self._joint_position_np(joint_map, "thumb_tip")
        index_tip = self._joint_position_np(joint_map, "index_tip")
        middle_tip = self._joint_position_np(joint_map, "middle_tip")
        return float(
            min(
                np.linalg.norm(thumb_tip - index_tip),
                np.linalg.norm(thumb_tip - middle_tip),
            )
        )

    @staticmethod
    def _joint_position_np(joint_map: Mapping[str, object], joint_name: str) -> np.ndarray:
        pos = joint_map[joint_name].position
        return np.array([pos.x, pos.y, pos.z], dtype=np.float64)

    def _finger_distal_flex(self, joint_map: Mapping[str, object], finger_prefix: str) -> float:
        pip = self._joint_angle_deg(joint_map, f"{finger_prefix}_pip")
        dip = self._joint_angle_deg(joint_map, f"{finger_prefix}_dip")
        return self._weighted_sum(pip, dip, self.config.pip_weight, self.config.dip_weight)

    @staticmethod
    def _weighted_sum(v1: float, v2: float, w1: float, w2: float) -> float:
        denom = max(w1 + w2, 1e-6)
        return (w1 * v1 + w2 * v2) / denom
