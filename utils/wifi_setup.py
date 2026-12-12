"""
Give the drone the name and password of a Wi-Fi network so that it can later join that
network in "router mode" (station mode). This script never makes the drone take off.

Usage:
    1. Power on the drone with the expansion module's switch in "direct mode", and connect
       the computer's Wi-Fi to RMTT-XXXXXX.
    2. conda activate drone
       python utils/wifi_setup.py
    3. Enter the Wi-Fi name and password when asked. The password is not shown while typing
       and is never stored or logged.
    4. After the drone answers OK: power off -> move the switch to "router mode" -> power on.
    5. Reconnect the computer to the home Wi-Fi, run python utils/find_drone.py to find the
       drone's new address, and put it in TELLO_IP in config.py.

To go back to direct mode: move the switch back, power-cycle the drone, and set TELLO_IP
back to "192.168.10.1".
"""
import getpass
import socket
import sys

# This step always happens in direct mode, so the address is fixed rather than read from
# config.TELLO_IP.
DIRECT_MODE_ADDRESS = ("192.168.10.1", 8889)


def send(sock: socket.socket, command: str, timeout: float = 5.0) -> str:
    """Send one SDK command and return the drone's reply, or "" if there is no reply."""
    sock.settimeout(timeout)
    try:
        sock.sendto(command.encode("utf-8"), DIRECT_MODE_ADDRESS)
        data, _ = sock.recvfrom(1024)
        return data.decode("utf-8", errors="replace").strip()
    except OSError:
        return ""


def main():
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)

    print("1/3 Checking the connection to the drone (direct mode)...")
    if send(sock, "command").lower() != "ok":
        print("\n[FAIL] Cannot reach the drone. Please check that:")
        print("   - the drone is powered on and the switch is in direct mode")
        print("   - the computer's Wi-Fi is connected to RMTT-XXXXXX (not the home Wi-Fi)")
        sys.exit(1)
    print("   [OK] Connected to the drone.\n")

    print("2/3 Enter the Wi-Fi network the drone should join:")
    ssid = input("   Wi-Fi name: ").strip()
    password = getpass.getpass("   Wi-Fi password (hidden while typing): ")
    if not ssid or not password:
        print("\n[FAIL] The name and the password must both be non-empty.")
        sys.exit(1)

    if " " in ssid or " " in password:
        print("\n[WARNING] The name or the password contains a space.")
        print("   The drone's setup command separates the name and the password with a space,")
        print("   so a value containing spaces is likely to be split wrongly and fail to connect.")
        print("   You can still try; if it fails, use a network whose name and password have no spaces.")
        if input("   Send it anyway? (y/N): ").strip().lower() != "y":
            print("   Cancelled. Nothing was changed on the drone.")
            sys.exit(0)

    print("\n3/3 Sending the Wi-Fi settings to the drone...")
    reply = send(sock, f"ap {ssid} {password}", timeout=10.0)
    if reply.lower().startswith("ok"):
        print(f"   [OK] The drone accepted the settings (reply: {reply!r}).\n")
        print("Next steps:")
        print("   1. Power off the drone.")
        print("   2. Move the switch on the side of the expansion module to router mode.")
        print("   3. Power the drone on again and wait for the indicator light to settle.")
        print("   4. Reconnect the computer's Wi-Fi to the home network.")
        print("   5. Run python utils/find_drone.py and put the address it finds in TELLO_IP in config.py.")
    elif reply:
        print(f"   [FAIL] The drone rejected the settings (reply: {reply!r}).")
        print("      Nothing was changed on the drone; direct mode still works as before.")
        sys.exit(1)
    else:
        print("   [WARNING] No reply received.")
        print("      Some firmware versions reboot right after accepting the settings without replying,")
        print("      so this is not necessarily a failure.")
        print("      You can continue: power off -> router mode -> power on -> python utils/find_drone.py.")
        print("      If the drone cannot be found, moving the switch back to direct mode restores the old behaviour.")


if __name__ == "__main__":
    main()
