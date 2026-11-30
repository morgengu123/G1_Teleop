from __future__ import annotations

"""
StretchSense XR Game / Reality OSC -> Inspire RH56DFTP runner.

Usage examples
==============

1) Print joint targets only:
    python stretchsense_to_inspire_rh56_runner.py --hand right --publish-mode print

2) Publish 12 joint targets through OSC:
    python stretchsense_to_inspire_rh56_runner.py ^
        --hand right ^
        --publish-mode osc ^
        --publish-ip 127.0.0.1 ^
        --publish-port 9010 ^
        --publish-osc-address /inspire/rh56/right/command

3) Publish JSON packets through UDP:
    python stretchsense_to_inspire_rh56_runner.py ^
        --hand left ^
        --publish-mode udp_json ^
        --publish-ip 127.0.0.1 ^
        --publish-port 9011

Calibration
===========

- The first valid frame is captured as the open-hand reference by default.
- You can type commands in the terminal, then press Enter:
    o  -> capture open reference from current hand pose
    c  -> capture closed reference from current hand pose
    r  -> clear calibration and wait for a new open reference
    q  -> quit
- If you prefer an automatic closed-hand calibration, set:
    --auto-capture-closed-delay 3.0
  Then keep the hand fully closed when the countdown ends.

Notes
=====

- The output joint order is fixed by `JOINT_ORDER` from `inspire_rh56_hand_mapper.py`.
- The default closed joint values are only a starting point and must be tuned on the real RH56 hand.
- The OSC message payload is 12 floats in `JOINT_ORDER`.
"""

import argparse
import asyncio
import json
import socket
import sys
import threading
import time
from dataclasses import dataclass
from queue import Empty, Queue
from typing import Dict, Optional

import numpy as np
from pythonosc.udp_client import SimpleUDPClient

from inspire_rh56_hand_mapper import JOINT_ORDER, InspireRH56HandMapper
from stretchsense_feature_extractor import StretchSenseFeatureExtractor
from stretchsense_kinematic_receiver import (
    HANDEDNESS_LEFT,
    HANDEDNESS_RIGHT,
    HandKinematicFrame,
    StretchSenseKinematicReceiver,
)


@dataclass
class LowPassFilter:
    alpha: float
    prev: Optional[np.ndarray] = None

    def update(self, x: np.ndarray) -> np.ndarray:
        if self.prev is None:
            self.prev = x.copy()
            return x
        y = self.alpha * x + (1.0 - self.alpha) * self.prev
        self.prev = y
        return y


class CommandReader:
    def __init__(self) -> None:
        self._queue: Queue[str] = Queue()
        self._stop_event = threading.Event()
        self._thread = threading.Thread(target=self._worker, daemon=True)

    def start(self) -> None:
        self._thread.start()

    def stop(self) -> None:
        self._stop_event.set()

    def get_nowait(self) -> Optional[str]:
        try:
            return self._queue.get_nowait()
        except Empty:
            return None

    def _worker(self) -> None:
        while not self._stop_event.is_set():
            try:
                line = sys.stdin.readline()
            except Exception:
                return
            if line == "":
                return
            cmd = line.strip().lower()
            if cmd:
                self._queue.put(cmd)


class BasePublisher:
    def publish(self, packet: Dict) -> None:
        raise NotImplementedError

    def close(self) -> None:
        return None


class PrintPublisher(BasePublisher):
    def __init__(self, print_hz: float) -> None:
        self.print_interval = 1.0 / max(print_hz, 1e-3)
        self.last_print_time = 0.0

    def publish(self, packet: Dict) -> None:
        now = time.perf_counter()
        if now - self.last_print_time < self.print_interval:
            return
        self.last_print_time = now
        print(
            f"[Publish] hand={packet['hand']} "
            f"joint_targets={packet['joint_targets']}"
        )


class OscPublisher(BasePublisher):
    def __init__(self, ip: str, port: int, osc_address: str) -> None:
        self.client = SimpleUDPClient(ip, port)
        self.osc_address = osc_address

    def publish(self, packet: Dict) -> None:
        values = [float(packet["joint_targets"][name]) for name in JOINT_ORDER]
        self.client.send_message(self.osc_address, values)


class UdpJsonPublisher(BasePublisher):
    def __init__(self, ip: str, port: int) -> None:
        self.target = (ip, port)
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)

    def publish(self, packet: Dict) -> None:
        payload = json.dumps(packet, ensure_ascii=False).encode("utf-8")
        self.sock.sendto(payload, self.target)

    def close(self) -> None:
        self.sock.close()


def create_publisher(args) -> BasePublisher:
    if args.publish_mode == "print":
        return PrintPublisher(print_hz=args.print_hz)
    if args.publish_mode == "osc":
        return OscPublisher(
            ip=args.publish_ip,
            port=args.publish_port,
            osc_address=args.publish_osc_address,
        )
    if args.publish_mode == "udp_json":
        return UdpJsonPublisher(ip=args.publish_ip, port=args.publish_port)
    raise ValueError(f"Unsupported publish mode: {args.publish_mode}")


def build_packet(
    frame: HandKinematicFrame,
    features: Dict[str, float],
    joint_targets: Dict[str, float],
) -> Dict:
    return {
        "timestamp_ns": time.time_ns(),
        "header_time": frame.header.time,
        "hand": frame.handedness_name(),
        "serial_number": frame.header.serial_number,
        "glove_type": frame.header.glove_type,
        "joint_order": list(JOINT_ORDER),
        "features": features,
        "joint_targets": joint_targets,
    }


def apply_array_to_joint_dict(arr: np.ndarray) -> Dict[str, float]:
    return {name: float(arr[i]) for i, name in enumerate(JOINT_ORDER)}


def print_status(
    frame: HandKinematicFrame,
    features: Dict[str, float],
    joint_targets: Dict[str, float],
    last_status_time: float,
    status_hz: float,
) -> float:
    now = time.perf_counter()
    if now - last_status_time < 1.0 / max(status_hz, 1e-3):
        return last_status_time

    compact_features = {
        key: round(features[key], 3)
        for key in (
            "thumb_opposition",
            "index_proximal_flex",
            "index_distal_flex",
            "middle_proximal_flex",
            "middle_distal_flex",
        )
    }
    compact_targets = {
        key: round(joint_targets[key], 3)
        for key in (
            "thumb_opposition",
            "index_proximal",
            "index_distal",
            "middle_proximal",
            "middle_distal",
        )
    }
    print(
        f"[Status] hand={frame.handedness_name()} "
        f"header_time={frame.header.time} "
        f"features={compact_features} "
        f"targets={compact_targets}"
    )
    return now


async def main_async(args) -> None:
    receiver = StretchSenseKinematicReceiver(
        listen_ip=args.listen_ip,
        listen_port=args.listen_port,
        print_summary=False,
    )
    await receiver.start()

    hand_id = HANDEDNESS_LEFT if args.hand == "left" else HANDEDNESS_RIGHT
    extractor = StretchSenseFeatureExtractor()
    mapper = InspireRH56HandMapper()
    publisher = create_publisher(args)
    lp_filter = LowPassFilter(alpha=float(np.clip(args.smoothing_alpha, 0.0, 1.0)))
    command_reader = CommandReader()
    command_reader.start()

    running = True
    auto_open_done = False
    auto_closed_capture_start: Optional[float] = None
    last_auto_closed_countdown_sec: Optional[int] = None
    last_status_time = 0.0

    print(f"[Runner] Listening on {args.listen_ip}:{args.listen_port}")
    print(f"[Runner] Selected hand: {args.hand}")
    print(f"[Runner] Publish mode: {args.publish_mode}")
    if args.publish_mode != "print":
        print(f"[Runner] Publish target: {args.publish_ip}:{args.publish_port}")
    if args.publish_mode == "osc":
        print(f"[Runner] OSC address: {args.publish_osc_address}")
    print("[Runner] Commands: o=open, c=closed, r=reset, q=quit")

    try:
        while running:
            cmd = command_reader.get_nowait()
            if cmd is not None:
                if cmd == "q":
                    print("[Runner] Quit requested.")
                    running = False
                    continue
                if cmd == "r":
                    extractor.clear_calibration()
                    lp_filter.prev = None
                    auto_open_done = False
                    auto_closed_capture_start = None
                    print("[Runner] Calibration cleared.")
                elif cmd in {"o", "c"}:
                    frame = receiver.get_latest_frame(hand_id)
                    if frame is None:
                        print("[Runner] No valid frame yet for manual calibration.")
                    elif cmd == "o":
                        extractor.capture_open_reference(frame)
                        auto_open_done = True
                        auto_closed_capture_start = time.perf_counter()
                        print("[Runner] Open reference captured.")
                    elif cmd == "c":
                        extractor.capture_closed_reference(frame)
                        print("[Runner] Closed reference captured.")
                else:
                    print(f"[Runner] Unknown command: {cmd}")

            frame = receiver.get_latest_frame(hand_id)
            if frame is None:
                await asyncio.sleep(0.005)
                continue

            if args.auto_capture_open and not auto_open_done:
                extractor.capture_open_reference(frame)
                auto_open_done = True
                auto_closed_capture_start = time.perf_counter()
                print("[Runner] Open reference auto-captured from first valid frame.")

            if (
                auto_open_done
                and not extractor.has_closed_reference()
                and args.auto_capture_closed_delay > 0.0
                and auto_closed_capture_start is not None
            ):
                elapsed = time.perf_counter() - auto_closed_capture_start
                remaining = args.auto_capture_closed_delay - elapsed
                if remaining <= 0.0:
                    extractor.capture_closed_reference(frame)
                    last_auto_closed_countdown_sec = None
                    print("[Runner] Closed reference auto-captured.")
                else:
                    remaining_sec = int(np.ceil(remaining))
                    if remaining_sec != last_auto_closed_countdown_sec:
                        last_auto_closed_countdown_sec = remaining_sec
                        print(
                            f"[Runner] Auto closed capture in {remaining_sec:d}s. "
                            "Keep the hand fully closed."
                        )

            if not extractor.has_open_reference():
                await asyncio.sleep(0.002)
                continue

            features_obj = extractor.extract(frame)
            features = features_obj.as_dict()

            joint_targets_obj = mapper.map_features(features_obj)
            joint_targets_array = joint_targets_obj.as_array()
            joint_targets_array = lp_filter.update(joint_targets_array)
            joint_targets = apply_array_to_joint_dict(joint_targets_array)

            packet = build_packet(frame=frame, features=features, joint_targets=joint_targets)
            publisher.publish(packet)

            if args.print_status:
                last_status_time = print_status(
                    frame=frame,
                    features=features,
                    joint_targets=joint_targets,
                    last_status_time=last_status_time,
                    status_hz=args.status_hz,
                )

            await asyncio.sleep(1.0 / max(args.command_hz, 1e-3))
    except KeyboardInterrupt:
        print("[Runner] Interrupted by user.")
    finally:
        command_reader.stop()
        publisher.close()
        receiver.stop()


def parse_args():
    parser = argparse.ArgumentParser(
        description="StretchSense OSC -> Inspire RH56DFTP runner"
    )
    parser.add_argument("--listen-ip", type=str, default="0.0.0.0")
    parser.add_argument("--listen-port", type=int, default=9002)
    parser.add_argument("--hand", type=str, choices=["left", "right"], default="right")

    parser.add_argument(
        "--publish-mode",
        type=str,
        choices=["print", "osc", "udp_json"],
        default="print",
    )
    parser.add_argument("--publish-ip", type=str, default="127.0.0.1")
    parser.add_argument("--publish-port", type=int, default=9010)
    parser.add_argument(
        "--publish-osc-address",
        type=str,
        default="/inspire/rh56/command",
    )

    parser.add_argument("--command-hz", type=float, default=60.0)
    parser.add_argument("--print-hz", type=float, default=5.0)
    parser.add_argument("--print-status", action="store_true")
    parser.add_argument("--status-hz", type=float, default=2.0)
    parser.add_argument("--smoothing-alpha", type=float, default=0.35)

    parser.set_defaults(auto_capture_open=True)
    parser.add_argument(
        "--auto-capture-open",
        dest="auto_capture_open",
        action="store_true",
        help="Auto-capture the first valid frame as the open-hand reference.",
    )
    parser.add_argument(
        "--no-auto-capture-open",
        dest="auto_capture_open",
        action="store_false",
        help="Disable automatic open-hand calibration.",
    )
    parser.add_argument(
        "--auto-capture-closed-delay",
        type=float,
        default=0.0,
        help="If > 0, auto-capture closed reference after this many seconds.",
    )
    return parser.parse_args()


if __name__ == "__main__":
    asyncio.run(main_async(parse_args()))

