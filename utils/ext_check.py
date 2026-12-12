"""
Check the RoboMaster TT expansion kit (open-source controller, LED, dot-matrix display and
front distance sensor). This script never makes the drone take off.

It talks to the drone over a plain UDP socket and prints every raw reply, so it shows
exactly what the drone answers to each expansion ("EXT") command.

Usage (drone powered on, computer able to reach it at TELLO_IP from config.py):
    conda activate drone
    python utils/ext_check.py

What to watch while it runs:
    - the LED on top of the controller should turn green, then go off
    - the dot-matrix display should show the letter "A", then clear
    - hold a hand about 30 cm in front of the drone during step 4: the distance should drop
"""
import os
import socket
import sys
import time

# Make config.py in the parent directory importable no matter where this script is run from.
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import TELLO_IP  # noqa: E402

ADDRESS = (TELLO_IP, 8889)


def drain(sock: socket.socket):
    """Throw away replies that arrived late, so they are not mistaken for the next answer."""
    sock.settimeout(0.05)
    try:
        while True:
            sock.recvfrom(1024)
    except OSError:
        pass


# This drone answers every EXT command with two packets: this noise line first, then the
# real answer. It is ignored so that the real answer is the one shown.
NOISE = "unknown command: keepalive"


def ask(sock: socket.socket, command: str, timeout: float = 3.0) -> str:
    """Send one command and return the reply, or "" if nothing came back in time."""
    drain(sock)
    try:
        sock.sendto(command.encode("utf-8"), ADDRESS)
    except OSError:
        return ""
    deadline = time.time() + timeout
    while time.time() < deadline:
        sock.settimeout(max(0.05, deadline - time.time()))
        try:
            data, _ = sock.recvfrom(1024)
        except OSError:
            break
        reply = data.decode("utf-8", errors="replace").strip()
        if reply != NOISE:
            return reply
    return ""


def show(sock: socket.socket, command: str) -> str:
    reply = ask(sock, command)
    print(f"   {command:<22} -> {reply!r}" if reply else f"   {command:<22} -> (no reply)")
    return reply


def main():
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)

    print(f"1/4 Connecting to the drone at {TELLO_IP} ...")
    if ask(sock, "command").lower() != "ok":
        print("   [FAIL] No answer. Check that the drone is on and the Wi-Fi is connected to it.")
        sys.exit(1)
    print("   [OK] Connected.\n")

    print("2/4 What the drone reports about itself:")
    show(sock, "sdk?")
    hardware = show(sock, "hardware?")
    show(sock, "battery?")
    if hardware.upper().startswith("RMTT"):
        print("   [OK] The drone sees the open-source controller.\n")
    else:
        print("   [WARNING] The drone does not report the open-source controller (expected 'RMTT').")
        print("             Check the short USB cable between the controller and the drone.\n")

    print("3/4 LED and dot-matrix display (watch the top of the drone):")
    show(sock, "EXT led 0 255 0")
    time.sleep(1.5)
    show(sock, "EXT mled s p A")
    time.sleep(2.0)
    show(sock, "EXT mled sc")
    show(sock, "EXT led 0 0 0")
    print()

    print("4/4 Front distance sensor, 5 readings (hold a hand ~30 cm in front of the drone):")
    good = 0
    for _ in range(5):
        reply = show(sock, "EXT tof?")
        parts = reply.split()
        if len(parts) == 2 and parts[0] == "tof" and parts[1].isdigit():
            good += 1
        time.sleep(0.8)

    print("\nResult:")
    if good:
        print(f"   [OK] The front distance sensor answered {good}/5 times (values are in millimetres;")
        print("        about 8190 means nothing is within range).")
    else:
        print("   [FAIL] The front distance sensor did not return a reading.")
        print("          If the LED and the display did react, the controller works and the problem is")
        print("          the sensor/display module or its connector; if nothing reacted, the controller")
        print("          itself is not responding (cable, or its firmware is not the factory one).")


if __name__ == "__main__":
    main()
