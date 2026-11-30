# teleop_inputs/openvr_wrist_source.py
from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Optional

import numpy as np
import openvr

from teleop_inputs.schemas import BimanualHumanFrame


@dataclass
class TrackerAssignment:
    left_index: int
    right_index: int
    left_serial: str
    right_serial: str


class OpenVRWristSource:
    """从 SteamVR/OpenVR 读取左右手腕 Vive Tracker 的位姿。

    职责:
    - 初始化 OpenVR
    - 通过 serial 绑定左右 tracker
    - 每次 poll 返回一个 BimanualHumanFrame

    不负责:
    - 坐标系转机器人
    - 中立位标定
    - IK
    """

    def __init__(
        self,
        left_tracker_serial: Optional[str] = None,
        right_tracker_serial: Optional[str] = None,
        debug: bool = False,
    ) -> None:
        self.left_tracker_serial = left_tracker_serial
        self.right_tracker_serial = right_tracker_serial
        self.debug = debug

        self.vr = None
        self.poses = None
        self.assignment: Optional[TrackerAssignment] = None

    def start(self) -> None:
        self.vr = openvr.init(openvr.VRApplication_Other)
        self.poses = (openvr.TrackedDevicePose_t * openvr.k_unMaxTrackedDeviceCount)()
        self.assignment = self._resolve_tracker_assignment()

        if self.debug:
            print("[OpenVR] started")
            print(f"[OpenVR] assignment={self.assignment}")

    def stop(self) -> None:
        try:
            openvr.shutdown()
        except Exception:
            pass

    def poll(self) -> BimanualHumanFrame:
        if self.vr is None or self.assignment is None:
            raise RuntimeError("OpenVRWristSource.start() must be called before poll().")

        self.vr.getDeviceToAbsoluteTrackingPose(
            openvr.TrackingUniverseRawAndUncalibrated,
            0.0,
            self.poses,
        )

        left_T, left_valid = self._read_tracker_transform(self.assignment.left_index)
        right_T, right_valid = self._read_tracker_transform(self.assignment.right_index)

        return BimanualHumanFrame(
            timestamp_ns=time.time_ns(),
            left_wrist_T=left_T,
            right_wrist_T=right_T,
            left_wrist_valid=left_valid,
            right_wrist_valid=right_valid,
            source_name="openvr_vive_trackers",
        )

    def _resolve_tracker_assignment(self) -> TrackerAssignment:
        trackers = self._list_trackers()
        if len(trackers) < 2:
            raise RuntimeError("Detected fewer than 2 SteamVR generic trackers.")

        serial_to_index = {serial: idx for idx, serial in trackers}

        if self.left_tracker_serial is not None:
            if self.left_tracker_serial not in serial_to_index:
                raise RuntimeError(f"Left tracker serial not found: {self.left_tracker_serial}")
            left_index = serial_to_index[self.left_tracker_serial]
            left_serial = self.left_tracker_serial
        else:
            left_index, left_serial = trackers[0]

        if self.right_tracker_serial is not None:
            if self.right_tracker_serial not in serial_to_index:
                raise RuntimeError(f"Right tracker serial not found: {self.right_tracker_serial}")
            right_index = serial_to_index[self.right_tracker_serial]
            right_serial = self.right_tracker_serial
        else:
            candidate = trackers[1] if trackers[1][0] != left_index else trackers[0]
            right_index, right_serial = candidate

        if left_index == right_index:
            raise RuntimeError("Left/right trackers resolved to the same device index.")

        return TrackerAssignment(
            left_index=left_index,
            right_index=right_index,
            left_serial=left_serial,
            right_serial=right_serial,
        )

    def _list_trackers(self) -> list[tuple[int, str]]:
        trackers: list[tuple[int, str]] = []
        for idx in range(openvr.k_unMaxTrackedDeviceCount):
            try:
                device_class = self.vr.getTrackedDeviceClass(idx)
                if device_class != openvr.TrackedDeviceClass_GenericTracker:
                    continue
                serial = self.vr.getStringTrackedDeviceProperty(idx, openvr.Prop_SerialNumber_String)
                trackers.append((idx, serial))
            except Exception:
                continue

        trackers.sort(key=lambda x: x[1])
        return trackers

    def _read_tracker_transform(self, tracker_index: int) -> tuple[np.ndarray, bool]:
        pose = self.poses[tracker_index]
        if not pose.bPoseIsValid:
            return np.eye(4, dtype=np.float64), False

        m = pose.mDeviceToAbsoluteTracking
        T = np.eye(4, dtype=np.float64)
        T[:3, :3] = np.array(
            [
                [float(m[0][0]), float(m[0][1]), float(m[0][2])],
                [float(m[1][0]), float(m[1][1]), float(m[1][2])],
                [float(m[2][0]), float(m[2][1]), float(m[2][2])],
            ],
            dtype=np.float64,
        )
        T[:3, 3] = np.array(
            [float(m[0][3]), float(m[1][3]), float(m[2][3])],
            dtype=np.float64,
        )
        return T, True