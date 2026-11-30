from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Iterable, Mapping

import numpy as np

from stretchsense_feature_extractor import FEATURE_NAMES, RH56Features


JOINT_ORDER = (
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
)


@dataclass
class InspireRH56JointTargets:
    values: Dict[str, float]

    def as_dict(self) -> Dict[str, float]:
        return dict(self.values)

    def as_array(self, joint_order: Iterable[str] = JOINT_ORDER) -> np.ndarray:
        return np.array([self.values[name] for name in joint_order], dtype=np.float64)


@dataclass
class InspireRH56HandMapperConfig:
    open_positions: Dict[str, float] = field(
        default_factory=lambda: {
            "thumb_opposition": 0.0,
            "thumb_cmc": 0.10,
            "thumb_mcp": 0.0,
            "thumb_dip": 0.0,
            "index_proximal": 0.10,
            "index_distal": 0.0,
            "middle_proximal": 0.10,
            "middle_distal": 0.0,
            "ring_proximal": 0.10,
            "ring_distal": 0.0,
            "pinky_proximal": 0.10,
            "pinky_distal": 0.0,
        }
    )
    closed_positions: Dict[str, float] = field(
        default_factory=lambda: {
            # Favor pinch formation over pure lateral adduction at the thumb base.
            #"thumb_opposition": 1.40,
            #"thumb_cmc": 0.31,
            #"thumb_mcp": 0.50,
            #"thumb_dip": 0.38,
            #"index_proximal": 1.03,
            #"index_distal": 1.14,
            #"middle_proximal": 1.30,
            #"middle_distal": 1.40,
            #"ring_proximal": 1.30,
            #"ring_distal": 1.40,
            #"pinky_proximal": 1.35,
            #"pinky_distal": 1.45,
            "thumb_opposition": 1.16,
            "thumb_cmc": 0.40,
            "thumb_mcp": 0.35,
            "thumb_dip": 0.20,
            "index_proximal": 1.43,
            "index_distal": 1.71,
            "middle_proximal": 1.43,
            "middle_distal": 1.71,
            "ring_proximal": 1.43,
            "ring_distal": 1.71,
            "pinky_proximal": 1.43,
            "pinky_distal": 1.71,
        }
    )


class InspireRH56HandMapper:
    """Map normalized RH56 features to robot joint targets.

    All output values are continuous targets between `open_positions` and
    `closed_positions`. Tune those two dictionaries to match your actual hand.
    """

    def __init__(self, config: InspireRH56HandMapperConfig | None = None) -> None:
        self.config = config if config is not None else InspireRH56HandMapperConfig()

    def map_features(self, features: RH56Features | Mapping[str, float]) -> InspireRH56JointTargets:
        if isinstance(features, RH56Features):
            feature_values = features.as_dict()
        else:
            feature_values = dict(features)

        missing = sorted(set(FEATURE_NAMES) - set(feature_values.keys()))
        if missing:
            raise KeyError(f"Missing RH56 features: {missing}")

        targets = {
            "thumb_opposition": self._lerp(
                "thumb_opposition",
                feature_values["thumb_opposition"],
            ),
            "thumb_cmc": self._lerp(
                "thumb_cmc",
                feature_values["thumb_cmc_flex"],
            ),
            "thumb_mcp": self._lerp(
                "thumb_mcp",
                feature_values["thumb_mcp_flex"],
            ),
            "thumb_dip": self._lerp(
                "thumb_dip",
                feature_values["thumb_dip_flex"],
            ),
            "index_proximal": self._lerp(
                "index_proximal",
                feature_values["index_proximal_flex"],
            ),
            "index_distal": self._lerp(
                "index_distal",
                feature_values["index_distal_flex"],
            ),
            "middle_proximal": self._lerp(
                "middle_proximal",
                feature_values["middle_proximal_flex"],
            ),
            "middle_distal": self._lerp(
                "middle_distal",
                feature_values["middle_distal_flex"],
            ),
            "ring_proximal": self._lerp(
                "ring_proximal",
                feature_values["ring_proximal_flex"],
            ),
            "ring_distal": self._lerp(
                "ring_distal",
                feature_values["ring_distal_flex"],
            ),
            "pinky_proximal": self._lerp(
                "pinky_proximal",
                feature_values["pinky_proximal_flex"],
            ),
            "pinky_distal": self._lerp(
                "pinky_distal",
                feature_values["pinky_distal_flex"],
            ),
        }
        return InspireRH56JointTargets(values=targets)

    def _lerp(self, joint_name: str, normalized_value: float) -> float:
        t = float(np.clip(normalized_value, 0.0, 1.0))
        open_pos = float(self.config.open_positions[joint_name])
        closed_pos = float(self.config.closed_positions[joint_name])
        return open_pos + t * (closed_pos - open_pos)

