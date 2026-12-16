"""
Find the drone's IP address on the home network when it is in router mode (station mode).
This script never makes the drone take off.

How it works: it sends the Tello "command" instruction (which only enters SDK mode and causes
no movement) to every address in the local subnet. Whichever host answers "ok" is the drone.

Usage (drone powered on in router mode, computer on the same Wi-Fi network):
    conda activate drone
    python utils/find_drone.py                 # detect the computer's subnet automatically
    python utils/find_drone.py 192.168.178     # or give the first three octets by hand
"""
import re
import socket
import subprocess
import sys
import time

TELLO_PORT = 8889
WAIT_SECONDS = 3.0


def local_ipv4_addresses():
    """Return the IPv4 addresses this computer currently has (excluding 127.x and 169.254.x)."""
    addresses = set()
    try:
        for info in socket.getaddrinfo(socket.gethostname(), None, socket.AF_INET):
            addresses.add(info[4][0])
    except OSError:
        pass
    # Also ask the OS which address it would use to reach the internet. Connecting a UDP
    # socket does not send any packet.
    probe = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        probe.connect(("192.0.2.1", 9))
        addresses.add(probe.getsockname()[0])
    except OSError:
        pass
    finally:
        probe.close()
    # On macOS (e.g., Internet Sharing on bridge100 -> 192.168.2.x) or multi-NIC setups,
    # inspect all active interfaces via ifconfig so secondary subnets are also discovered.
    try:
        out = subprocess.check_output(["ifconfig"], text=True, stderr=subprocess.DEVNULL)
        for ip in re.findall(r"\binet\s+(\d+\.\d+\.\d+\.\d+)\b", out):
            addresses.add(ip)
    except Exception:
        pass
    return sorted(
        a for a in addresses
        if not a.startswith("127.") and not a.startswith("169.254.")
    )


def scan(prefix: str):
    """Send "command" to prefix.1 .. prefix.254 and return the addresses that answered ok."""
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    sock.settimeout(0.2)
    for host in range(1, 255):
        try:
            sock.sendto(b"command", (f"{prefix}.{host}", TELLO_PORT))
        except OSError:
            pass  # Skip addresses we cannot send to (e.g. the broadcast address).

    found = []
    deadline = time.time() + WAIT_SECONDS
    while time.time() < deadline:
        try:
            data, addr = sock.recvfrom(1024)
        except OSError:
            continue
        if data.strip().lower() == b"ok" and addr[0] not in found:
            found.append(addr[0])
    sock.close()
    return found


def main():
    if len(sys.argv) > 1:
        prefixes = [sys.argv[1].rstrip(".")]
    else:
        prefixes = sorted({ip.rsplit(".", 1)[0] for ip in local_ipv4_addresses()})
        if not prefixes:
            print("[FAIL] Could not detect the computer's subnet. Give it by hand, for example:")
            print("       python utils/find_drone.py 192.168.178")
            sys.exit(1)

    found = []
    for prefix in prefixes:
        print(f"Scanning {prefix}.1 - {prefix}.254 ...")
        found += scan(prefix)

    if not found:
        print("\n[FAIL] No drone found. Please check that:")
        print("   - the drone is powered on and the switch is in router mode")
        print("   - the computer and the drone are on the same Wi-Fi network")
        print("   - the name and password sent by wifi_setup.py were correct")
        print("     (a name or password containing spaces may fail to connect)")
        print("   To restore the old behaviour: move the switch back to direct mode and power-cycle the drone.")
        sys.exit(1)

    print("\n[OK] Drone found:")
    for ip in found:
        print(f"   {ip}")
    print(f'\nSet TELLO_IP in config.py to "{found[0]}", then run python utils/ground_check.py to confirm.')


if __name__ == "__main__":
    main()
