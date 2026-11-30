from __future__ import annotations

"""
StretchSense OSC -> Isaac Sim G1 hand teleoperation runner.

Usage examples
==============

1) Listen on UDP 5000 and drive both hands:
    ./isaaclab.sh -p scripts/teleop/stretchsense_to_g1_hand_runner.py \
        --listen-port 5000 \
        --print-status

2) Manual calibration:
    ./isaaclab.sh -p scripts/teleop/stretchsense_to_g1_hand_runner.py \
        --listen-port 5000 \
        --no-auto-capture-open \
        --debug

    Then type commands in the terminal and press Enter:
        o   -> capture open reference for both valid hands
        c   -> capture closed reference for both valid hands
        ol  -> capture open reference for left hand only
        or  -> capture open reference for right hand only
        cl  -> capture closed reference for left hand only
        cr  -> capture closed reference for right hand only
        r   -> clear all calibration
        q   -> quit

3) Slow and smooth debug run:
    ./isaaclab.sh -p scripts/teleop/stretchsense_to_g1_hand_runner.py \
        --listen-port 5000 \
        --command-hz 60 \
        --smoothing-alpha 0.2 \
        --debug
"""

import argparse
import asyncio
import os
import sys
import threading
import time
from dataclasses import dataclass
from queue import Empty, Queue
from typing import Dict, Optional

import numpy as np

from isaaclab.app import AppLauncher

THIS_DIR = os.path.dirname(os.path.abspath(__file__))
PARENT_DIR = os.path.dirname(THIS_DIR)
sys.path.insert(0, THIS_DIR)
sys.path.insert(0, PARENT_DIR)

parser = argparse.ArgumentParser(description="StretchSense OSC -> Isaac Sim G1 hand teleoperation")
parser.add_argument("--listen-ip", type=str, default="0.0.0.0")
parser.add_argument("--listen-port", type=int, default=5000)
parser.add_argument(
    "--command-hz",
    type=float,
    default=0.0,
    help="Max hand update rate in Hz. Use 0 to update every simulation step.",
)
parser.add_argument("--print-status", action="store_true")
parser.add_argument("--status-hz", type=float, default=2.0)
parser.add_argument("--smoothing-alpha", type=float, default=0.35)
parser.add_argument("--debug", action="store_true")

parser.set_defaults(auto_capture_open=True)
parser.add_argument(
    "--auto-capture-open",
    dest="auto_capture_open",
    action="store_true",
    help="Capture the first valid frame as the open-hand reference.",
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
    help="If > 0, capture the closed reference after this delay from each open capture.",
)

parser.set_defaults(enable_left_hand=True, enable_right_hand=True)
parser.add_argument("--no-left-hand", dest="enable_left_hand", action="store_false")
parser.add_argument("--no-right-hand", dest="enable_right_hand", action="store_false")

AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

import isaaclab.sim as sim_utils
from isaaclab.scene import InteractiveScene
from isaaclab.sim import SimulationContext

from g1_pink_teleop.g1_hand_controller import HAND_TARGET_NAMES, build_g1_hand_controller
from g1_pink_teleop.g1_scene import G1TeleopSceneCfg
from stretchsense_feature_extractor import StretchSenseFeatureExtractor
from stretchsense_kinematic_receiver import (
    HANDEDNESS_LEFT,
    HANDEDNESS_RIGHT,
    HandKinematicFrame,
    StretchSenseKinematicReceiver,
)
from inspire_rh56_hand_mapper import InspireRH56HandMapper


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


@dataclass
class HandRuntimeState:
    name: str
    handedness: int
    enabled: bool
    extractor: StretchSenseFeatureExtractor
    mapper: InspireRH56HandMapper
    filter: LowPassFilter
    auto_open_done: bool = False
    open_capture_time: Optional[float] = None
    last_countdown_sec: Optional[int] = None
    latest_features: Optional[Dict[str, float]] = None
    latest_targets: Optional[Dict[str, float]] = None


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


class StretchSenseReceiverThread:
    def __init__(self, listen_ip: str, listen_port: int, print_summary: bool = False) -> None:
        self.receiver = StretchSenseKinematicReceiver(
            listen_ip=listen_ip,
            listen_port=listen_port,
            print_summary=print_summary,
        )
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._ready_event = threading.Event()
        self._loop: Optional[asyncio.AbstractEventLoop] = None
        self._start_exception: Optional[BaseException] = None

    def start(self) -> None:
        self._thread.start()
        if not self._ready_event.wait(timeout=5.0):
            raise RuntimeError("StretchSense receiver thread did not start in time.")
        if self._start_exception is not None:
            raise RuntimeError(f"Failed to start StretchSense receiver: {self._start_exception}")

    def stop(self) -> None:
        if self._loop is not None:
            self._loop.call_soon_threadsafe(self._shutdown)
        self._thread.join(timeout=2.0)

    def get_latest_frame(self, handedness: int) -> Optional[HandKinematicFrame]:
        return self.receiver.get_latest_frame(handedness)

    def _run(self) -> None:
        loop = asyncio.new_event_loop()
        self._loop = loop
        asyncio.set_event_loop(loop)
        try:
            loop.run_until_complete(self.receiver.start())
        except BaseException as exc:
            self._start_exception = exc
            self._ready_event.set()
            loop.close()
            return

        self._ready_event.set()
        try:
            loop.run_forever()
        finally:
            self.receiver.stop()
            loop.close()

    def _shutdown(self) -> None:
        self.receiver.stop()
        if self._loop is not None:
            self._loop.stop()


def reset_hand_state(state: HandRuntimeState) -> None:
    state.extractor.clear_calibration()
    state.filter.prev = None
    state.auto_open_done = False
    state.open_capture_time = None
    state.last_countdown_sec = None
    state.latest_features = None
    state.latest_targets = None


def capture_open_reference(state: HandRuntimeState, frame: Optional[HandKinematicFrame]) -> bool:
    if not state.enabled or frame is None:
        return False
    state.extractor.capture_open_reference(frame)
    state.auto_open_done = True
    state.open_capture_time = time.perf_counter()
    state.last_countdown_sec = None
    print(f"[CALIB] Open reference captured for {state.name} hand.")
    return True


def capture_closed_reference(state: HandRuntimeState, frame: Optional[HandKinematicFrame]) -> bool:
    if not state.enabled or frame is None:
        return False
    if not state.extractor.has_open_reference():
        print(f"[CALIB] Cannot capture closed reference for {state.name} before open reference.")
        return False
    state.extractor.capture_closed_reference(frame)
    state.last_countdown_sec = None
    print(f"[CALIB] Closed reference captured for {state.name} hand.")
    return True


def process_command(cmd: str, states: Dict[str, HandRuntimeState], frames: Dict[str, Optional[HandKinematicFrame]]) -> bool:
    if cmd == "q":
        print("[Runner] Quit requested.")
        return False
    if cmd == "r":
        for state in states.values():
            reset_hand_state(state)
        print("[Runner] Cleared all hand calibration.")
        return True
    if cmd == "rl":
        reset_hand_state(states["left"])
        print("[Runner] Cleared left-hand calibration.")
        return True
    if cmd == "rr":
        reset_hand_state(states["right"])
        print("[Runner] Cleared right-hand calibration.")
        return True
    if cmd == "o":
        capture_open_reference(states["left"], frames["left"])
        capture_open_reference(states["right"], frames["right"])
        return True
    if cmd == "ol":
        capture_open_reference(states["left"], frames["left"])
        return True
    if cmd == "or":
        capture_open_reference(states["right"], frames["right"])
        return True
    if cmd == "c":
        capture_closed_reference(states["left"], frames["left"])
        capture_closed_reference(states["right"], frames["right"])
        return True
    if cmd == "cl":
        capture_closed_reference(states["left"], frames["left"])
        return True
    if cmd == "cr":
        capture_closed_reference(states["right"], frames["right"])
        return True
    print(f"[Runner] Unknown command: {cmd}")
    return True


def maybe_auto_capture_open(state: HandRuntimeState, frame: Optional[HandKinematicFrame]) -> None:
    if not state.enabled or frame is None:
        return
    if args_cli.auto_capture_open and not state.auto_open_done:
        capture_open_reference(state, frame)


def maybe_auto_capture_closed(state: HandRuntimeState, frame: Optional[HandKinematicFrame]) -> None:
    if not state.enabled or frame is None:
        return
    if state.extractor.has_closed_reference():
        return
    if args_cli.auto_capture_closed_delay <= 0.0:
        return
    if state.open_capture_time is None:
        return

    remaining = args_cli.auto_capture_closed_delay - (time.perf_counter() - state.open_capture_time)
    if remaining <= 0.0:
        capture_closed_reference(state, frame)
        return

    remaining_sec = int(np.ceil(remaining))
    if remaining_sec != state.last_countdown_sec:
        state.last_countdown_sec = remaining_sec
        print(
            f"[CALIB] {state.name} hand auto closed capture in {remaining_sec:d}s. "
            "Keep that hand fully closed."
        )


def print_status(states: Dict[str, HandRuntimeState], last_status_time: float) -> float:
    now = time.perf_counter()
    if now - last_status_time < 1.0 / max(args_cli.status_hz, 1e-3):
        return last_status_time

    for side in ("left", "right"):
        state = states[side]
        if not state.enabled or state.latest_targets is None or state.latest_features is None:
            continue
        compact_features = {
            key: round(state.latest_features[key], 3)
            for key in (
                "thumb_opposition",
                "index_proximal_flex",
                "index_distal_flex",
                "middle_proximal_flex",
                "middle_distal_flex",
            )
        }
        compact_targets = {
            key: round(state.latest_targets[key], 3)
            for key in (
                "thumb_opposition",
                "index_proximal",
                "index_distal",
                "middle_proximal",
                "middle_distal",
            )
        }
        print(
            f"[STATUS] {state.name} "
            f"features={compact_features} "
            f"targets={compact_targets}"
        )
    return now


def main() -> None:
    sim_cfg = sim_utils.SimulationCfg(device=args_cli.device)
    sim = SimulationContext(sim_cfg)
    sim.set_camera_view([2.5, -2.5, 2.0], [0.0, 0.0, 0.9])

    scene_cfg = G1TeleopSceneCfg(num_envs=1, env_spacing=2.0, replicate_physics=True)
    scene = InteractiveScene(scene_cfg)

    sim.reset()
    scene.reset()
    scene.update(sim.get_physics_dt())

    robot = scene["robot"]

    default_root_state = robot.data.default_root_state.clone()
    default_root_state[:, :3] += scene.env_origins
    robot.write_root_pose_to_sim(default_root_state[:, :7])
    robot.write_root_velocity_to_sim(default_root_state[:, 7:])

    default_joint_pos = robot.data.default_joint_pos.clone()
    default_joint_vel = robot.data.default_joint_vel.clone()
    robot.write_joint_state_to_sim(default_joint_pos, default_joint_vel)
    robot.set_joint_position_target(default_joint_pos)
    scene.write_data_to_sim()
    sim.step()
    scene.update(sim.get_physics_dt())

    for _ in range(20):
        robot.set_joint_position_target(default_joint_pos)
        scene.write_data_to_sim()
        sim.step()
        scene.update(sim.get_physics_dt())

    hold_joint_pos = robot.data.joint_pos.clone()
    hand_ctrl = build_g1_hand_controller(robot)

    receiver_thread = StretchSenseReceiverThread(
        listen_ip=args_cli.listen_ip,
        listen_port=args_cli.listen_port,
        print_summary=False,
    )
    receiver_thread.start()

    command_reader = CommandReader()
    command_reader.start()

    states = {
        "left": HandRuntimeState(
            name="left",
            handedness=HANDEDNESS_LEFT,
            enabled=args_cli.enable_left_hand,
            extractor=StretchSenseFeatureExtractor(),
            mapper=InspireRH56HandMapper(),
            filter=LowPassFilter(alpha=float(np.clip(args_cli.smoothing_alpha, 0.0, 1.0))),
        ),
        "right": HandRuntimeState(
            name="right",
            handedness=HANDEDNESS_RIGHT,
            enabled=args_cli.enable_right_hand,
            extractor=StretchSenseFeatureExtractor(),
            mapper=InspireRH56HandMapper(),
            filter=LowPassFilter(alpha=float(np.clip(args_cli.smoothing_alpha, 0.0, 1.0))),
        ),
    }

    sim_dt = sim.get_physics_dt()
    last_status_time = 0.0
    last_wait_time = 0.0
    last_debug_time = 0.0
    last_command_update_time = 0.0

    print(f"[Runner] StretchSense listener: {args_cli.listen_ip}:{args_cli.listen_port}")
    print(f"[Runner] Left hand enabled: {args_cli.enable_left_hand}")
    print(f"[Runner] Right hand enabled: {args_cli.enable_right_hand}")
    print(f"[Runner] Auto open capture: {args_cli.auto_capture_open}")
    print(f"[Runner] Auto closed delay: {args_cli.auto_capture_closed_delay:.2f}s")
    print(f"[Runner] Smoothing alpha: {args_cli.smoothing_alpha:.2f}")
    print("[Runner] Commands: o/c/ol/or/cl/cr/r/rl/rr/q")
    if args_cli.debug:
        print("[DEBUG] hand joint mapping:", hand_ctrl.get_joint_debug_info())

    try:
        while simulation_app.is_running():
            frames = {
                "left": receiver_thread.get_latest_frame(HANDEDNESS_LEFT),
                "right": receiver_thread.get_latest_frame(HANDEDNESS_RIGHT),
            }

            cmd = command_reader.get_nowait()
            if cmd is not None:
                should_continue = process_command(cmd, states, frames)
                if not should_continue:
                    break

            for side in ("left", "right"):
                state = states[side]
                frame = frames[side]
                maybe_auto_capture_open(state, frame)
                maybe_auto_capture_closed(state, frame)

            should_update_commands = True
            if args_cli.command_hz > 0.0:
                now = time.perf_counter()
                should_update_commands = (now - last_command_update_time) >= (
                    1.0 / max(args_cli.command_hz, 1e-3)
                )
            else:
                now = time.perf_counter()

            if should_update_commands:
                last_command_update_time = now
                for side in ("left", "right"):
                    state = states[side]
                    frame = frames[side]

                    if not state.enabled:
                        continue
                    if frame is None:
                        continue
                    if not state.extractor.has_open_reference():
                        continue

                    features_obj = state.extractor.extract(frame)
                    raw_targets = state.mapper.map_features(features_obj).as_array()
                    filtered_targets = state.filter.update(raw_targets)

                    state.latest_features = features_obj.as_dict()
                    state.latest_targets = {
                        name: float(filtered_targets[i])
                        for i, name in enumerate(HAND_TARGET_NAMES)
                    }

            if (
                args_cli.enable_left_hand and frames["left"] is None
                and args_cli.enable_right_hand and frames["right"] is None
            ) or (
                args_cli.enable_left_hand and not args_cli.enable_right_hand and frames["left"] is None
            ) or (
                args_cli.enable_right_hand and not args_cli.enable_left_hand and frames["right"] is None
            ):
                now = time.perf_counter()
                if now - last_wait_time > 1.0:
                    print("[WAIT] Waiting for StretchSense frames...")
                    last_wait_time = now

            full_target = hold_joint_pos.clone()
            full_target = hand_ctrl.apply_to_full_target(
                full_target,
                left_targets=states["left"].latest_targets if states["left"].enabled else None,
                right_targets=states["right"].latest_targets if states["right"].enabled else None,
            )
            robot.set_joint_position_target(full_target)

            if args_cli.print_status:
                last_status_time = print_status(states, last_status_time)

            if args_cli.debug and time.perf_counter() - last_debug_time > 0.5:
                for side in ("left", "right"):
                    state = states[side]
                    if state.latest_targets is not None:
                        print(f"[DEBUG] {side}_targets={state.latest_targets}")
                last_debug_time = time.perf_counter()

            scene.write_data_to_sim()
            sim.step()
            scene.update(sim_dt)
    except KeyboardInterrupt:
        print("[Runner] Interrupted by user.")
    finally:
        command_reader.stop()
        receiver_thread.stop()
        simulation_app.close()


if __name__ == "__main__":
    main()

