"""
Tello ground connection check: connects and reads status only; never takes off.

Usage (connect your computer to the TELLO-XXXXXX or RMTT-XXXXXX Wi-Fi first,
or ensure TELLO_IP in config.py points to the drone in router mode):
    conda activate tello_drone
    python utils/ground_check.py
"""
import logging
import os
import sys

from djitellopy import Tello

# Make config.py in the parent directory importable no matter where this script is run from.
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import TELLO_IP  # noqa: E402
from tello_tools import query_expansion  # noqa: E402

logging.getLogger("djitellopy").setLevel(logging.WARNING)


def main():
    print(f"1/3 Connecting to Tello ({TELLO_IP}, takes ~5 seconds)...")
    tello = Tello(host=TELLO_IP)
    tello.RESPONSE_TIMEOUT = 7
    try:
        tello.connect()
    except Exception as e:
        print(f"\n[FAIL] Connection failed: {e}\n")
        msg = str(e).lower()
        if "state packet" in msg:
            print("   Command was sent, but no state packets were received from the drone.")
            print("   -> Likely blocked by a firewall; ensure UDP ports 8889/8890/11111 are open.")
        else:
            print("   Possible causes:")
            print("   -> Computer Wi-Fi is not connected to TELLO-XXXXXX / RMTT-XXXXXX")
            print("   -> Drone is powered off or indicator light is not blinking yellow")
            print("   -> Drone powered itself off after being idle; power it on again")
        sys.exit(1)

    print("   [OK] Connected!\n")
    print("2/3 Reading drone status:")
    print(f"   Battery     : {tello.get_battery()} %")
    print(f"   Temperature : {tello.get_temperature()} C")
    print(f"   Height      : {tello.get_height()} cm (should be 0 on the ground)")
    try:
        print(f"   SDK version : {tello.query_sdk_version()}")
    except Exception:
        pass

    # Front ToF sensor (only present on RoboMaster TT with the expansion kit).
    # main.py relies on it before forward moves and refuses to fly forward if unreadable.
    front_ok = False
    try:
        # query_expansion skips the "unknown command: keepalive" noise packet this drone
        # sends before every real expansion reply.
        response = str(query_expansion(tello, "EXT tof?", "tof") or "no tof reply").strip()
        parts = response.split()
        if len(parts) == 2 and parts[0] == "tof" and parts[1].isdigit():
            front_ok = True
            mm = int(parts[1])
            note = "no obstacle in range" if mm >= 8000 else "hold a hand in front to verify the reading drops"
            print(f"   Front ToF   : {mm // 10} cm ({note})")
        else:
            print(f"   Front ToF   : unreadable (drone reply: {response!r})")
    except Exception as e:
        print(f"   Front ToF   : unreadable ({e})")

    battery = tello.get_battery()
    print("\n3/3 Summary:")
    if battery < 20:
        print(f"   [WARN] Battery is only {battery}%. Tello refuses takeoff below ~10%; charge it first.")
    else:
        print("   [OK] Everything looks good. Ready for a test flight.")
    if not front_ok:
        print("   [WARN] Front distance sensor unreadable; main.py will refuse all forward moves.")
        print("          -> Check the expansion kit connection, or set REQUIRE_FRONT_SENSOR = False in config.py.")

    tello.end()


if __name__ == "__main__":
    main()
