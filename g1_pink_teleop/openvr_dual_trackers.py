from dataclasses import dataclass
from typing import Optional

import numpy as np
import openvr

@dataclass
class TrackerInfo:
    index: int
    serial: str

class DualOpenVRTrackers:
    def __init__(self, left_serial: Optional[str], right_serial: Optional[str], debug: bool = False):
        self.left_serial = left_serial
        self.right_serial = right_serial
        self.debug = debug

        try:
            self.vr = openvr.init(openvr.VRApplication_Other)
        except Exception as e:
            raise RuntimeError(f"can't connect to SteamVR: {e}") from e

        self.poses = (openvr.TrackedDevicePose_t * openvr.k_unMaxTrackedDeviceCount)()
        self.left_tracker: Optional[TrackerInfo] = None
        self.right_tracker: Optional[TrackerInfo] = None
        self._resolve_dual_trackers()

    def shutdown(self):
        try:
            openvr.shutdown()
        except Exception:
            pass

    def _list_trackers(self) -> list[TrackerInfo]:
        trackers: list[TrackerInfo] = []
        for i in range(openvr.k_unMaxTrackedDeviceCount):
            try:
                if self.vr.getTrackedDeviceClass(i) != openvr.TrackedDeviceClass_GenericTracker:
                    continue
                serial = self.vr.getStringTrackedDeviceProperty(i, openvr.Prop_SerialNumber_String)
                trackers.append(TrackerInfo(index=i, serial=serial))
            except Exception:
                continue
        trackers.sort(key=lambda t: t.serial)
        return trackers

    def _resolve_dual_trackers(self):
        trackers = self._list_trackers()
        if len(trackers) < 2:
            raise RuntimeError("At least two Vive Trackers（GenericTracker）were not detected.")

        if self.debug:
            print("[OpenVR] Detected trackers:")
            for t in trackers:
                print(f"  index={t.index}, serial={t.serial}")

        serial_map = {t.serial: t for t in trackers}

        if self.left_serial is not None:
            if self.left_serial not in serial_map:
                raise RuntimeError(f"left tracker serial not fund: {self.left_serial}")
            left = serial_map[self.left_serial]
        else:
            left = trackers[0]

        if self.right_serial is not None:
            if self.right_serial not in serial_map:
                raise RuntimeError(f"right tracker serial not fund: {self.right_serial}")
            right = serial_map[self.right_serial]
        else:
            candidates = [t for t in trackers if t.index != left.index]
            right = candidates[0]

        if left.index == right.index:
            raise RuntimeError("The left and right trackers detected the same device.")

        self.left_tracker = left
        self.right_tracker = right

        print("[OpenVR] Tracker assignment:")
        print(f"  left : index={left.index}, serial={left.serial}")
        print(f"  right: index={right.index}, serial={right.serial}")

    def _read_transform(self, index: int) -> tuple[np.ndarray, bool]:
        pose = self.poses[index]
        if not pose.bPoseIsValid:
            return np.eye(4, dtype=np.float64), False

        m = pose.mDeviceToAbsoluteTracking
        t = np.eye(4, dtype=np.float64)
        t[:3, :3] = np.array(
            [
                [float(m[0][0]), float(m[0][1]), float(m[0][2])],
                [float(m[1][0]), float(m[1][1]), float(m[1][2])],
                [float(m[2][0]), float(m[2][1]), float(m[2][2])],
            ],
            dtype=np.float64,
        )
        t[:3, 3] = np.array([float(m[0][3]), float(m[1][3]), float(m[2][3])], dtype=np.float64)
        return t, True

    def poll(self) -> tuple[tuple[np.ndarray, bool], tuple[np.ndarray, bool]]:
        self.vr.getDeviceToAbsoluteTrackingPose(openvr.TrackingUniverseRawAndUncalibrated, 0.0, self.poses)
        left = self._read_transform(self.left_tracker.index)
        right = self._read_transform(self.right_tracker.index)
        return left, right
