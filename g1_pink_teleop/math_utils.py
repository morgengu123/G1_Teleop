import numpy as np

def make_transform(rot: np.ndarray, trans: np.ndarray) -> np.ndarray:
    t = np.eye(4, dtype=np.float64)
    t[:3, :3] = rot
    t[:3, 3] = trans
    return t

def invert_transform(t: np.ndarray) -> np.ndarray:
    r = t[:3, :3]
    p = t[:3, 3]
    t_inv = np.eye(4, dtype=np.float64)
    t_inv[:3, :3] = r.T
    t_inv[:3, 3] = -r.T @ p
    return t_inv

def change_basis_rotation(h: np.ndarray, r: np.ndarray) -> np.ndarray:
    return h @ r @ h.T

def change_basis_position(h: np.ndarray, p: np.ndarray) -> np.ndarray:
    return h @ p

def scaled_delta(delta: np.ndarray, pos_scale: float, use_orientation: bool) -> np.ndarray:
    out = np.eye(4, dtype=np.float64)
    if use_orientation:
        out[:3, :3] = delta[:3, :3]
    out[:3, 3] = delta[:3, 3] * pos_scale
    return out
