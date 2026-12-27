import logging
import re
import time
from typing import Callable, Optional

from config import MAX_MOVE_CM, REQUIRE_FRONT_SENSOR, FRONT_SAFETY_MARGIN_CM, FRONT_SENSOR_RANGE_CM

MIN_MOVE_CM = 20  # Minimum movement distance supported by Tello hardware

# How long to keep collecting reply packets after an expansion ("EXT") command, in seconds.
EXPANSION_REPLY_WINDOW = 0.4

# The front sensor returns 8190/8191 mm (about 819 cm) when nothing is within its range.
# Any reading at or above this value is treated as "no obstacle detected".
FRONT_OUT_OF_RANGE_CM = 800


def query_expansion(tello, command: str, expected_prefix: str) -> Optional[str]:
    """
    Send an expansion-kit command such as "EXT tof?" and return the reply that starts with
    `expected_prefix` (for example "tof"), or None if no such reply arrived.

    Why this is needed: on this RoboMaster TT (controller firmware esp32v1.0.0.22) every EXT
    command is answered with TWO packets, first the noise line "unknown command: keepalive"
    and then the real answer ("tof 8191", "led ok", ...). djitellopy returns only the first
    packet, so it reported the noise and left the real answer queued, where it would have
    been mistaken for the reply to the NEXT command. This helper collects all packets for a
    short time, picks the one we asked for, and leaves the queue empty.
    """
    # The real djitellopy object exposes its queue of unread replies; the simulator does not.
    get_udp_object = getattr(tello, "get_own_udp_object", None)
    pending = get_udp_object()["responses"] if get_udp_object else None

    # Silence djitellopy while we do this: it would log the noise packet as if it were the
    # answer ("Response EXT tof?: 'unknown command: keepalive'"), which is misleading.
    tello_logger = logging.getLogger("djitellopy")
    previous_level = tello_logger.level
    tello_logger.setLevel(logging.WARNING)
    try:
        if pending is not None:
            pending.clear()
        replies = [str(tello.send_read_command(command))]

        if pending is not None:
            deadline = time.time() + EXPANSION_REPLY_WINDOW
            while time.time() < deadline:
                while pending:
                    replies.append(pending.pop(0).decode("utf-8", errors="replace"))
                time.sleep(0.02)
    finally:
        tello_logger.setLevel(previous_level)

    for reply in replies:
        reply = reply.strip()
        if reply.startswith(expected_prefix):
            return reply
    logging.warning(f"No '{expected_prefix}' reply to {command!r}; received: {replies!r}")
    return None


class DroneTools:
    """
    Wraps all drone control tools callable by the LLM.
    Each public method is an independent, atomic drone action.
    """
    def __init__(self, tello_instance, video_streamer=None, dry_run: bool = False,
                 hand_move: Optional[Callable[[str], bool]] = None):
        self.tello = tello_instance
        self.video_streamer = video_streamer  # set after VideoStreamer is started
        # Practice mode (config.DRY_RUN): flight commands are never sent. hand_move(instruction)
        # shows what to do by hand and returns False if the user stopped instead.
        self.dry_run = dry_run
        self.hand_move = hand_move
        self.dry_flying = False  # practice mode: whether the drone is "in the air" (held up)

    def is_flying(self) -> bool:
        return self.dry_flying if self.dry_run else self.tello.is_flying

    def _practice(self, instruction: str, done: str) -> str:
        """Practice mode: ask the user to do the move by hand instead of flying it."""
        if self.hand_move is not None and not self.hand_move(instruction):
            return "Refused: the user stopped this practice command."
        return f"{done} (practice mode: done by hand)"

    def _explain_failure(self, action: str, error: Exception) -> str:
        """Turn a low-level failure into a message that says what happened and what to do."""
        text = str(error)
        if 'motor stop' in text.lower():
            # The drone answered, but its motors are off: it is on the ground. This happens
            # when it landed by itself (15 s without a command, low battery, overheating)
            # while the program still believed it was flying. Record the real state so the
            # keepalive thread and the exit handler stop treating it as airborne.
            self.tello.is_flying = False
            return (f"{action} failed: the drone is on the ground with its motors stopped "
                    "(it may have landed by itself). Send 'takeoff' first.")
        if 'not joystick' in text.lower():
            return (f"{action} failed: Tello rejected the move ('error Not joystick'). "
                    "This usually means the drone is already auto-landing (overheating / low battery), "
                    "still busy finishing the previous move, or the room is too dark for downward "
                    "visual positioning.")
        if isinstance(error, OSError):
            return (f"{action} failed: lost the network connection to the drone ({text}). "
                    "It may have powered off (overheating or low battery) or the Wi-Fi may have "
                    "dropped. Reconnect the Wi-Fi to the drone and restart the program.")
        return f"{action} failed: {text}"

    def takeoff(self) -> str:
        """Commands the drone to take off from the ground."""
        if self.dry_run:
            result = self._practice("Lift the drone to about 80 cm above the floor, camera facing forward",
                                    "Drone took off successfully.")
            self.dry_flying = not result.startswith("Refused")
            return result
        try:
            # Tello SDK's takeoff is blocking and returns only after succeeding or failing.
            self.tello.takeoff()
            return "Drone took off successfully."
        except Exception as e:
            logging.error(f"Error during takeoff: {e}")
            return self._explain_failure("Takeoff", e)

    def land(self) -> str:
        """Commands the drone to land on the ground."""
        if self.dry_run:
            self.dry_flying = False
            return self._practice("Put the drone down", "Drone landed successfully.")
        try:
            self.tello.land()
            return "Drone landed successfully."
        except Exception as e:
            logging.error(f"Error during landing: {e}")
            return self._explain_failure("Landing", e)

    def move(self, direction: str, distance_cm: int) -> str:
        """
        Moves the drone in a specific direction for a certain distance.

        :param direction: Must be one of ['forward', 'back', 'left', 'right', 'up', 'down'].
        :param distance_cm: Distance in cm, must be between 20 and MAX_MOVE_CM (see config.py).
        Forward moves check the front distance sensor first and are refused if clearance is insufficient.
        """
        direction = {'backward': 'back', 'backwards': 'back', 'forwards': 'forward'}.get(
            str(direction).strip().lower(), direction
        )
        if direction not in ['forward', 'back', 'left', 'right', 'up', 'down']:
            return f"Error: invalid direction '{direction}'."
        # LLMs occasionally pass numeric arguments as strings or floats; coerce safely to int.
        try:
            if isinstance(distance_cm, bool):
                raise ValueError
            distance_cm = int(float(distance_cm))
        except (TypeError, ValueError):
            return f"Error: invalid distance '{distance_cm}'; must be an integer (cm)."
        if not MIN_MOVE_CM <= distance_cm <= MAX_MOVE_CM:
            logging.warning(f"Move refused: {direction} {distance_cm} cm exceeds safety limits.")
            return (f"Refused: distance {distance_cm} cm is outside the safe range. "
                    f"Single moves must be between {MIN_MOVE_CM} and {MAX_MOVE_CM} cm.")

        if direction != 'forward':
            return self._move_once(direction, distance_cm)

        # The front sensor sees only about FRONT_SENSOR_RANGE_CM ahead, so it can vouch for at
        # most that minus the safety margin. Longer forward moves are flown in equal pieces of
        # at most that length, with a sensor check before each piece.
        longest_checked = max(MIN_MOVE_CM, FRONT_SENSOR_RANGE_CM - FRONT_SAFETY_MARGIN_CM)
        pieces = -(-distance_cm // longest_checked)  # ceiling division
        sizes = [distance_cm // pieces + (1 if i < distance_cm % pieces else 0) for i in range(pieces)]
        if pieces > 1:
            logging.info(f"Forward {distance_cm} cm is longer than the front sensor can check "
                         f"({longest_checked} cm): flying it as {' + '.join(map(str, sizes))} cm.")
        done = 0
        for size in sizes:
            refusal = self._check_front_clearance(size)
            if refusal:
                logging.warning(refusal)
                return refusal if done == 0 else f"Refused after moving forward {done} cm: {refusal}"
            result = self._move_once('forward', size)
            if not result.startswith("Moved"):
                return result if done == 0 else f"Moved forward {done} cm, then: {result}"
            done += size
        return f"Moved forward by {distance_cm} cm." if pieces == 1 else (
            f"Moved forward by {distance_cm} cm (in {pieces} pieces, front sensor checked before each).")

    def _move_once(self, direction: str, distance_cm: int) -> str:
        if self.dry_run:
            return self._practice(f"Move the drone {direction} {distance_cm} cm",
                                  f"Moved {direction} by {distance_cm} cm.")
        try:
            move_func = getattr(self.tello, f"move_{direction}")
            move_func(distance_cm)
            return f"Moved {direction} by {distance_cm} cm."
        except Exception as e:
            logging.error(f"Error moving {direction}: {e}")
            return self._explain_failure("Move", e)

    def _read_front_distance_cm(self) -> Optional[int]:
        """
        Read the front ToF distance sensor in cm, or return None if unavailable.
        Uses the RoboMaster TT expansion kit command `EXT tof?`, which replies "tof 1234" (mm).
        A reading near 8190 mm indicates no obstacle within range and is normal.
        """
        try:
            response = query_expansion(self.tello, "EXT tof?", "tof")
        except Exception as e:
            logging.warning(f"Failed to read front distance sensor: {e}")
            return None
        if response is None:
            return None
        match = re.fullmatch(r"\s*tof\s+(\d+)\s*", str(response))
        if not match:
            logging.warning(f"Could not parse front distance sensor reply: {response!r}")
            return None
        return int(match.group(1)) // 10

    def _check_front_clearance(self, distance_cm: int) -> Optional[str]:
        """Check front clearance before flying forward. Returns None if safe, or a refusal reason."""
        front_cm = self._read_front_distance_cm()
        if front_cm is None:
            if REQUIRE_FRONT_SENSOR:
                return ("Refused: front distance sensor could not be read, so forward flight "
                        "is blocked for safety. (Standard Tello drones lack a front sensor; "
                        "set REQUIRE_FRONT_SENSOR = False in config.py to fly without it.)")
            logging.warning("Front distance sensor unavailable; flying forward without obstacle protection.")
            return None
        needed_cm = distance_cm + FRONT_SAFETY_MARGIN_CM
        # Show the reading every time, so it is visible that the check ran and what it saw.
        # The sensor reports about 819 cm when nothing is within its range (roughly 1 m).
        if front_cm >= FRONT_OUT_OF_RANGE_CM:
            logging.info(f"Front distance sensor: nothing within range. "
                         f"Need {needed_cm} cm clear to fly forward {distance_cm} cm -> allowed.")
        else:
            verdict = "allowed" if front_cm >= needed_cm else "REFUSED"
            logging.info(f"Front distance sensor: obstacle at {front_cm} cm. "
                         f"Need {needed_cm} cm clear to fly forward {distance_cm} cm -> {verdict}.")
        if front_cm < needed_cm:
            return (f"Refused: front obstacle is only {front_cm} cm away; "
                    f"moving forward {distance_cm} cm requires at least {needed_cm} cm "
                    f"(including {FRONT_SAFETY_MARGIN_CM} cm safety margin).")
        return None

    def rotate(self, direction: str, degrees: int) -> str:
        """
        Rotates the drone clockwise or counter-clockwise.

        :param direction: Must be one of ['clockwise', 'counter_clockwise'].
        :param degrees: Rotation angle in degrees, must be between 1 and 360.
        """
        if direction not in ['clockwise', 'counter_clockwise']:
            return f"Error: invalid rotation direction '{direction}'."
        try:
            if isinstance(degrees, bool):
                raise ValueError
            degrees = int(float(degrees))
        except (TypeError, ValueError):
            return f"Error: invalid angle '{degrees}'; must be an integer (degrees)."
        if not 1 <= degrees <= 360:
            return f"Error: invalid angle {degrees}. Degrees must be between 1 and 360."

        if self.dry_run:
            turn = "right (clockwise)" if direction == 'clockwise' else "left (counter-clockwise)"
            return self._practice(f"Turn the drone {turn} by {degrees} degrees",
                                  f"Rotated {direction} by {degrees} degrees.")
        try:
            if direction == 'clockwise':
                self.tello.rotate_clockwise(degrees)
            else:
                self.tello.rotate_counter_clockwise(degrees)
            return f"Rotated {direction} by {degrees} degrees."
        except Exception as e:
            logging.error(f"Error during rotation: {e}")
            return self._explain_failure("Rotation", e)

    def get_battery(self) -> str:
        """Gets the current battery percentage of the drone."""
        try:
            battery_level = self.tello.get_battery()
            return f"Current drone battery: {battery_level}%."
        except Exception as e:
            logging.error(f"Error reading battery: {e}")
            return f"Failed to read battery: {e}"

    def capture_image(self) -> str:
        """
        Captures the current camera frame and saves it as a PNG in result/captures/.
        Use when the user asks to take a photo, capture an image, or save a screenshot.
        Returns the saved file path on success, or an error message.
        """
        if self.video_streamer is None:
            return "Capture failed: video streamer is not available."
        return self.video_streamer.capture_frame()

    def emergency_stop(self) -> str:
        """Immediately stops all motors of the drone. Use only in an emergency."""
        if self.dry_run:
            self.dry_flying = False
            return "Emergency stop (practice mode: nothing was sent to the drone)."
        try:
            self.tello.emergency()
            self.tello.is_flying = False
            return "Emergency stop activated! All motors shut off."
        except Exception as e:
            logging.error(f"Error during emergency stop: {e}")
            return f"Emergency stop failed: {e}"
