from __future__ import annotations

import argparse
import asyncio
import json
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, List, Optional

from pythonosc.dispatcher import Dispatcher
from pythonosc.osc_server import AsyncIOOSCUDPServer

# ----------------------------------------------------------------------
# Constants
# ----------------------------------------------------------------------

OSC_ADDRESS_KINEMATIC = "/v1/animation/kinematic/all"

HANDEDNESS_UNKNOWN = 0
HANDEDNESS_LEFT = 1
HANDEDNESS_RIGHT = 2

# Based on the official reality-osc-bridge joint naming.
# This list has 26 joints, matching XR_HAND_JOINT_COUNT_EXT.
JOINT_NAMES = [
    "palm",
    "hand",
    "thumb_cmc",
    "thumb_mcp",
    "thumb_dip",
    "thumb_tip",
    "index_cmc",
    "index_mcp",
    "index_pip",
    "index_dip",
    "index_tip",
    "middle_cmc",
    "middle_mcp",
    "middle_pip",
    "middle_dip",
    "middle_tip",
    "ring_cmc",
    "ring_mcp",
    "ring_pip",
    "ring_dip",
    "ring_tip",
    "pinky_cmc",
    "pinky_mcp",
    "pinky_pip",
    "pinky_dip",
    "pinky_tip",
]

XR_HAND_JOINT_COUNT_EXT = len(JOINT_NAMES)

# ----------------------------------------------------------------------
# Data classes
# ----------------------------------------------------------------------

@dataclass
class Vec3:
    x: float
    y: float
    z: float

@dataclass
class Quat:
    x: float
    y: float
    z: float
    w: float

@dataclass
class JointPose:
    name: str
    position: Vec3
    orientation: Quat

@dataclass
class PacketHeader:
    time: int
    profile_id: int
    handedness: int
    serial_number: str
    glove_type: str

@dataclass
class HandKinematicFrame:
    received_timestamp_ns: int
    header: PacketHeader
    joints: List[JointPose]

    def handedness_name(self) -> str:
        if self.header.handedness == HANDEDNESS_LEFT:
            return "left"
        if self.header.handedness == HANDEDNESS_RIGHT:
            return "right"
        return "unknown"

# ----------------------------------------------------------------------
# Receiver
# ----------------------------------------------------------------------

class StretchSenseKinematicReceiver:
    def __init__(
        self,
        listen_ip: str = "0.0.0.0",
        listen_port: int = 9002,
        osc_address: str = OSC_ADDRESS_KINEMATIC,
        print_summary: bool = True,
        save_jsonl: Optional[Path] = None,
    ) -> None:
        self.listen_ip = listen_ip
        self.listen_port = listen_port
        self.osc_address = osc_address
        self.print_summary = print_summary
        self.save_jsonl = save_jsonl

        self.dispatcher = Dispatcher()
        self.dispatcher.map(self.osc_address, self._handle_kinematic)

        self.server = None
        self.transport = None

        self.latest_frames: Dict[int, HandKinematicFrame] = {}
        self.message_count = 0

        if self.save_jsonl is not None:
            self.save_jsonl.parent.mkdir(parents=True, exist_ok=True)

    async def start(self) -> None:
        loop = asyncio.get_running_loop()
        self.server = AsyncIOOSCUDPServer(
            (self.listen_ip, self.listen_port),
            self.dispatcher,
            loop,
        )
        self.transport, _ = await self.server.create_serve_endpoint()
        print(f"[StretchSenseReceiver] Listening on {self.listen_ip}:{self.listen_port}")
        print(f"[StretchSenseReceiver] OSC address: {self.osc_address}")

    def stop(self) -> None:
        if self.transport is not None:
            self.transport.close()
            self.transport = None

    def get_latest_frame(self, handedness: int) -> Optional[HandKinematicFrame]:
        return self.latest_frames.get(handedness)

    def _handle_kinematic(self, addr: str, *args) -> None:
        self.message_count += 1

        if len(args) < 5:
            print(f"[StretchSenseReceiver] Invalid packet: header too short, len={len(args)}")
            return

        try:
            header = PacketHeader(
                time=int(args[0]),
                profile_id=int(args[1]),
                handedness=int(args[2]),
                serial_number=str(args[3]),
                glove_type=str(args[4]),
            )
        except Exception as exc:
            print(f"[StretchSenseReceiver] Failed to parse header: {exc}")
            return

        payload = args[5:]

        if len(payload) % 7 != 0:
            print(
                "[StretchSenseReceiver] Invalid payload length: "
                f"{len(payload)} values, expected 7 * joint_count"
            )
            return

        joint_count = len(payload) // 7

        if joint_count != XR_HAND_JOINT_COUNT_EXT:
            print(
                "[StretchSenseReceiver] Warning: joint_count="
                f"{joint_count}, expected {XR_HAND_JOINT_COUNT_EXT}"
            )

        joints: List[JointPose] = []
        for i in range(joint_count):
            base = i * 7
            try:
                pos = Vec3(
                    x=float(payload[base + 0]),
                    y=float(payload[base + 1]),
                    z=float(payload[base + 2]),
                )
                ori = Quat(
                    x=float(payload[base + 3]),
                    y=float(payload[base + 4]),
                    z=float(payload[base + 5]),
                    w=float(payload[base + 6]),
                )
            except Exception as exc:
                print(f"[StretchSenseReceiver] Failed to parse joint {i}: {exc}")
                return

            name = JOINT_NAMES[i] if i < len(JOINT_NAMES) else f"joint_{i}"
            joints.append(JointPose(name=name, position=pos, orientation=ori))

        frame = HandKinematicFrame(
            received_timestamp_ns=time.time_ns(),
            header=header,
            joints=joints,
        )

        self.latest_frames[header.handedness] = frame

        if self.save_jsonl is not None:
            self._append_jsonl(frame)

        if self.print_summary:
            self._print_summary(frame)

    def _append_jsonl(self, frame: HandKinematicFrame) -> None:
        line = json.dumps(asdict(frame), ensure_ascii=False)
        with self.save_jsonl.open("a", encoding="utf-8") as f:
            f.write(line + "\n")

    def _print_summary(self, frame: HandKinematicFrame) -> None:
        hand_name = frame.handedness_name()
        joint_lookup = {joint.name: joint for joint in frame.joints}

        thumb_tip = joint_lookup.get("thumb_tip")
        index_tip = joint_lookup.get("index_tip")
        middle_tip = joint_lookup.get("middle_tip")
        palm = joint_lookup.get("palm")

        parts = [
            f"hand={hand_name}",
            f"serial={frame.header.serial_number}",
            f"glove_type={frame.header.glove_type}",
            f"joints={len(frame.joints)}",
        ]

        if palm is not None:
            parts.append(
                "palm="
                f"({palm.position.x:.3f},{palm.position.y:.3f},{palm.position.z:.3f})"
            )
        if thumb_tip is not None:
            parts.append(
                "thumb_tip="
                f"({thumb_tip.position.x:.3f},{thumb_tip.position.y:.3f},{thumb_tip.position.z:.3f})"
            )
        if index_tip is not None:
            parts.append(
                "index_tip="
                f"({index_tip.position.x:.3f},{index_tip.position.y:.3f},{index_tip.position.z:.3f})"
            )
        if middle_tip is not None:
            parts.append(
                "middle_tip="
                f"({middle_tip.position.x:.3f},{middle_tip.position.y:.3f},{middle_tip.position.z:.3f})"
            )

        print("[Kinematic] " + " | ".join(parts))

# ----------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------

async def main_async(args) -> None:
    receiver = StretchSenseKinematicReceiver(
        listen_ip=args.listen_ip,
        listen_port=args.listen_port,
        osc_address=args.osc_address,
        print_summary=not args.quiet,
        save_jsonl=Path(args.save_jsonl) if args.save_jsonl else None,
    )

    await receiver.start()

    try:
        while True:
            await asyncio.sleep(1.0)
    except KeyboardInterrupt:
        print("[StretchSenseReceiver] Shutting down...")
    finally:
        receiver.stop()

def parse_args():
    parser = argparse.ArgumentParser(description="StretchSense kinematic OSC receiver")
    parser.add_argument("--listen-ip", type=str, default="0.0.0.0")
    parser.add_argument("--listen-port", type=int, default=9002)
    parser.add_argument("--osc-address", type=str, default=OSC_ADDRESS_KINEMATIC)
    parser.add_argument("--save-jsonl", type=str, default=None)
    parser.add_argument("--quiet", action="store_true")
    return parser.parse_args()

if __name__ == "__main__":
    args = parse_args()
    asyncio.run(main_async(args))
