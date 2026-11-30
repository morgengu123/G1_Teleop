from dataclasses import dataclass
import numpy as np

from .math_utils import invert_transform

@dataclass
class CalibState:
    calibrated: bool = False
    left_neutral: np.ndarray | None = None
    right_neutral: np.ndarray | None = None

class SE3DeltaCalibrator:
    def __init__(self):
        self.state = CalibState()

    def reset(self):
        self.state = CalibState()

    def maybe_calibrate(self, left_T: np.ndarray, right_T: np.ndarray, left_valid: bool, right_valid: bool) -> bool:
        if self.state.calibrated:
            return True
        if not (left_valid and right_valid):
            return False

        self.state.left_neutral = left_T.copy()
        self.state.right_neutral = right_T.copy()
        self.state.calibrated = True
        return True

    def compute_delta(self, left_T: np.ndarray, right_T: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        left_delta = invert_transform(self.state.left_neutral) @ left_T
        right_delta = invert_transform(self.state.right_neutral) @ right_T
        return left_delta, right_delta
