from __future__ import annotations

"""
XR Game local UDP/OSC relay for forwarding glove packets from Windows to Ubuntu.

Typical setup
=============

Windows:
    XR Game -> localhost:9002
    python xrgame_udp_relay.py --listen-port 9002 --forward-ip 192.168.10.2 --forward-port 5000

Ubuntu:
    python stretchsense_kinematic_debug.py --listen-ip 0.0.0.0 --listen-port 5000 --print-hz 2 --show-delta

Notes
=====

- This relay forwards raw UDP payloads unchanged. OSC packets stay OSC packets.
- If XR Game uses a different local port, change `--listen-port`.
- If you want to forward only one sender, you can bind to `127.0.0.1`.
"""

import argparse
import socket
import time


def parse_args():
    parser = argparse.ArgumentParser(description="Relay XR Game UDP packets to another host")
    parser.add_argument("--listen-ip", type=str, default="0.0.0.0")
    parser.add_argument("--listen-port", type=int, default=9002)
    parser.add_argument("--forward-ip", type=str, required=True)
    parser.add_argument("--forward-port", type=int, required=True)
    parser.add_argument("--buffer-size", type=int, default=65535)
    parser.add_argument("--print-hz", type=float, default=1.0)
    return parser.parse_args()


def main():
    args = parse_args()

    recv_sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    recv_sock.bind((args.listen_ip, args.listen_port))

    send_sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    forward_target = (args.forward_ip, args.forward_port)

    packet_count = 0
    byte_count = 0
    last_print_time = time.perf_counter()
    print_interval = 1.0 / max(args.print_hz, 1e-3)

    print(f"[Relay] Listening on {args.listen_ip}:{args.listen_port}")
    print(f"[Relay] Forwarding to {args.forward_ip}:{args.forward_port}")

    try:
        while True:
            data, src = recv_sock.recvfrom(args.buffer_size)
            send_sock.sendto(data, forward_target)

            packet_count += 1
            byte_count += len(data)

            now = time.perf_counter()
            if now - last_print_time >= print_interval:
                elapsed = now - last_print_time
                pps = packet_count / max(elapsed, 1e-6)
                kbps = byte_count / max(elapsed, 1e-6) / 1024.0
                print(
                    f"[Relay] src={src[0]}:{src[1]} packets_per_sec={pps:.1f} "
                    f"throughput_kib_per_sec={kbps:.1f}"
                )
                packet_count = 0
                byte_count = 0
                last_print_time = now
    except KeyboardInterrupt:
        print("[Relay] Stopped by user.")
    finally:
        recv_sock.close()
        send_sock.close()


if __name__ == "__main__":
    main()
