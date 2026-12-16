import logging
import time
import numpy as np


class MockFrameReader:
    """Mock replacement for djitellopy's FrameReader that always returns a black frame."""
    def __init__(self):
        # Create a 960x720 black frame (standard Tello resolution)
        self.frame = np.zeros((720, 960, 3), dtype=np.uint8)


class MockTello:
    """
    Simulated Tello drone class for debugging without real hardware.
    Implements the key djitellopy.Tello methods and logs actions to the console.
    """
    def __init__(self):
        self.is_flying = False
        self.speed = 10
        self.battery = 100
        self.stream_on = False
        # Simulated front obstacle distance in millimeters. 8190 means no obstacle in range.
        # Lower this value (e.g. 600) while debugging to test forward-clearance refusal.
        self.front_tof_mm = 8190
        logging.info("--- MOCK TELLO INITIALIZED ---")

    def connect(self):
        logging.info("SIMULATOR: Connecting to Tello...")
        time.sleep(1)
        logging.info("SIMULATOR: Connection successful.")
        return True

    def takeoff(self):
        if not self.is_flying:
            logging.info("SIMULATOR: Takeoff command received.")
            self.is_flying = True
        else:
            logging.warning("SIMULATOR: Drone is already flying.")

    def land(self):
        if self.is_flying:
            logging.info("SIMULATOR: Land command received.")
            self.is_flying = False
        else:
            logging.warning("SIMULATOR: Drone is already on the ground.")

    def emergency(self):
        logging.critical("SIMULATOR: EMERGENCY command received! Motors stopped.")
        self.is_flying = False

    def move(self, direction, x):
        logging.info(f"SIMULATOR: Move command: {direction} for {x} cm.")

    def move_left(self, x): self.move("left", x)
    def move_right(self, x): self.move("right", x)
    def move_forward(self, x): self.move("forward", x)
    def move_back(self, x): self.move("back", x)
    def move_up(self, x): self.move("up", x)
    def move_down(self, x): self.move("down", x)

    def rotate_clockwise(self, x):
        logging.info(f"SIMULATOR: Rotate clockwise for {x} degrees.")

    def rotate_counter_clockwise(self, x):
        logging.info(f"SIMULATOR: Rotate counter-clockwise for {x} degrees.")

    def set_speed(self, x):
        self.speed = x
        logging.info(f"SIMULATOR: Speed set to {x}.")

    def get_battery(self):
        logging.info(f"SIMULATOR: Querying battery. Returning {self.battery}%.")
        return self.battery

    def send_read_command(self, command):
        if command == "battery?":
            # main.py's keepalive thread sends this query every few seconds; log at debug
            # level to avoid flooding the console.
            logging.debug(f"SIMULATOR: Keepalive battery query. Returning {self.battery}.")
            return str(self.battery)
        if command == "EXT tof?":
            logging.info(f"SIMULATOR: Querying front ToF. Returning {self.front_tof_mm} mm.")
            return f"tof {self.front_tof_mm}"
        logging.warning(f"SIMULATOR: Unknown read command: {command}")
        return "unknown command"

    def streamon(self):
        logging.info("SIMULATOR: Video stream ON.")
        self.stream_on = True

    def streamoff(self):
        logging.info("SIMULATOR: Video stream OFF.")
        self.stream_on = False

    def get_frame_read(self):
        logging.info("SIMULATOR: Frame reader requested.")
        return MockFrameReader()
