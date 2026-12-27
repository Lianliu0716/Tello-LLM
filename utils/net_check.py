"""
Check the network before a flight: can this computer reach the drone, the internet and the
Ollama server at the same time? This script never makes the drone take off.

Run it in the same setup you fly in (e.g. computer on the drone's Wi-Fi plus phone USB
tethering for internet):
    conda activate drone
    python utils/net_check.py

It prints a short verdict and saves a full report (including Windows network adapters,
their priority and routes) to result/net_check_<time>.txt, which you can read later, after
going back to a network with internet.
"""
import os
import socket
import subprocess
import sys
import time
import urllib.request
from datetime import datetime

PROJECT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT)

from dotenv import load_dotenv  # noqa: E402

load_dotenv(os.path.join(PROJECT, ".env"))
from config import TELLO_IP  # noqa: E402

POWERSHELL = "/mnt/c/Windows/System32/WindowsPowerShell/v1.0/powershell.exe"
TAILSCALE = "/mnt/c/Program Files/Tailscale/tailscale.exe"

report = []


def log(text=""):
    print(text)
    report.append(text)


def check_drone():
    """Send "command" (enters SDK mode, no movement) and wait for "ok"."""
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    sock.settimeout(3)
    try:
        sock.sendto(b"command", (TELLO_IP, 8889))
        reply = sock.recvfrom(1024)[0].decode(errors="replace").strip()
        return True, f"answered '{reply}'"
    except OSError as e:
        return False, f"no answer ({e})"
    finally:
        sock.close()


def check_url(url, timeout=8):
    started = time.time()
    try:
        with urllib.request.urlopen(url, timeout=timeout) as r:
            body = r.read(200).decode(errors="replace").strip()
        return True, f"OK in {time.time() - started:.1f}s {body if 'version' in body else ''}".strip()
    except Exception as e:
        return False, f"failed after {time.time() - started:.1f}s ({e})"


def windows(command, title):
    """Run a read-only Windows command and add its output to the report (not printed)."""
    report.append(f"\n----- {title} -----")
    try:
        raw = subprocess.run(command, capture_output=True, timeout=30).stdout
        # Windows prints in the system code page (cp950 for Traditional Chinese), not UTF-8.
        for encoding in ("utf-8", "cp950"):
            try:
                out = raw.decode(encoding)
                break
            except UnicodeDecodeError:
                continue
        else:
            out = raw.decode("utf-8", errors="replace")
        report.append(out.replace("\r", ""))
    except Exception as e:
        report.append(f"(could not run: {e})")


def main():
    log(f"Network check {datetime.now():%Y-%m-%d %H:%M:%S}")
    server = (os.getenv("OLLAMA_HOST") or "").strip()
    results = {}
    for name, (ok, detail) in [
        ("Drone", check_drone()),
        ("Internet", check_url("https://www.google.com")),
        ("Ollama server", check_url(server.rstrip("/") + "/api/version") if server
         else (False, "OLLAMA_HOST is not set in .env")),
    ]:
        results[name] = ok
        log(f"  {'OK  ' if ok else 'FAIL'}  {name:14} {detail}")

    log()
    if all(results.values()):
        log("All good: you can start main.py.")
    elif not results["Drone"]:
        log("The drone does not answer: is it on, and is this computer on its Wi-Fi "
            f"(or, in router mode, is TELLO_IP = {TELLO_IP} right)?")
    elif not results["Internet"]:
        log("No internet while connected to the drone: the phone's USB tethering is not used. "
            "Check that USB tethering is on and the phone has mobile data; see the report for "
            "which adapter Windows uses for the internet.")
    else:
        log("Internet works but the Ollama server does not answer: check that Tailscale is "
            "connected (Windows tray icon), or wait a minute after changing networks.")

    if os.path.exists(POWERSHELL):
        windows([POWERSHELL, "-NoProfile", "-Command",
                 "Get-NetIPInterface -AddressFamily IPv4 | Sort-Object InterfaceMetric | "
                 "Format-Table InterfaceAlias,InterfaceMetric,ConnectionState -AutoSize | Out-String -Width 150"],
                "Windows adapters (lower metric = preferred)")
        windows([POWERSHELL, "-NoProfile", "-Command",
                 "Get-NetRoute -DestinationPrefix 0.0.0.0/0 | Format-Table InterfaceAlias,NextHop,RouteMetric "
                 "-AutoSize | Out-String -Width 150"],
                "Windows default routes (where internet traffic goes)")
        windows([POWERSHELL, "-NoProfile", "-Command",
                 "Get-NetAdapter | Format-Table Name,InterfaceDescription,Status,LinkSpeed -AutoSize | "
                 "Out-String -Width 150"], "Windows network adapters")
    if os.path.exists(TAILSCALE):
        windows([TAILSCALE, "status"], "Tailscale status")
    windows(["ip", "-4", "-br", "addr"], "WSL addresses")
    windows(["ip", "route"], "WSL routes")

    os.makedirs(os.path.join(PROJECT, "result"), exist_ok=True)
    path = os.path.join(PROJECT, "result", f"net_check_{datetime.now():%Y%m%d_%H%M%S}.txt")
    with open(path, "w") as f:
        f.write("\n".join(report) + "\n")
    print(f"\nFull report saved to {path}")


if __name__ == "__main__":
    main()
