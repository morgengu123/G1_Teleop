from __future__ import annotations

import argparse
import asyncio
import time

from inspire_rh56_hand_mapper import InspireRH56HandMapper
from stretchsense_feature_extractor import StretchSenseFeatureExtractor
from stretchsense_kinematic_receiver import (
    HANDEDNESS_LEFT,
    HANDEDNESS_RIGHT,
    StretchSenseKinematicReceiver,
)


async def main_async(args) -> None:
    receiver = StretchSenseKinematicReceiver(
        listen_ip=args.listen_ip,
        listen_port=args.listen_port,
        print_summary=False,
    )
    await receiver.start()

    extractors = {
        HANDEDNESS_LEFT: StretchSenseFeatureExtractor(),
        HANDEDNESS_RIGHT: StretchSenseFeatureExtractor(),
    }
    mapper = InspireRH56HandMapper()

    hand_id = HANDEDNESS_LEFT if args.hand == "left" else HANDEDNESS_RIGHT
    last_print = 0.0

    print(f"[Pipeline] Listening on {args.listen_ip}:{args.listen_port}")
    print(f"[Pipeline] Selected hand: {args.hand}")
    print("[Pipeline] First valid frame will be captured as open reference.")

    try:
        while True:
            frame = receiver.get_latest_frame(hand_id)
            if frame is None:
                await asyncio.sleep(0.01)
                continue

            extractor = extractors[hand_id]
            if not extractor.has_open_reference():
                extractor.capture_open_reference(frame)
                print(f"[Pipeline] Captured open reference for {args.hand} hand.")

            features = extractor.extract(frame)
            joint_targets = mapper.map_features(features)

            now = time.perf_counter()
            if now - last_print >= 1.0 / max(args.print_hz, 1e-3):
                last_print = now
                print(f"[{args.hand}] features={features.as_dict()}")
                print(f"[{args.hand}] joint_targets={joint_targets.as_dict()}")
                print("-" * 100)

            await asyncio.sleep(0.002)
    except KeyboardInterrupt:
        print("[Pipeline] Shutting down...")
    finally:
        receiver.stop()


def parse_args():
    parser = argparse.ArgumentParser(
        description="Minimal StretchSense -> RH56DFTP feature and target demo"
    )
    parser.add_argument("--listen-ip", type=str, default="0.0.0.0")
    parser.add_argument("--listen-port", type=int, default=9002)
    parser.add_argument("--hand", type=str, choices=["left", "right"], default="right")
    parser.add_argument("--print-hz", type=float, default=2.0)
    return parser.parse_args()


if __name__ == "__main__":
    asyncio.run(main_async(parse_args()))

