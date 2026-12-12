import logging
import time
import numpy as np

class MockFrameReader:
    """模拟 djitellopy 的 FrameReader，总是返回一个黑色的图像。"""
    def __init__(self):
        # 创建一个 960x720 的黑色图像 (Tello的标准分辨率)
        self.frame = np.zeros((720, 960, 3), dtype=np.uint8)

class MockTello:
    """
    一个模拟的 Tello 类，用于在没有真实无人机时进行调试。
    它实现了 djitellopy.Tello 的关键方法，但只在控制台打印日志。
    """
    def __init__(self):
        self.is_flying = False
        self.speed = 10
        self.battery = 100
        self.stream_on = False
        # 模拟前方障碍物的距离（毫米）。8190 表示前方没有障碍物（超出量程）。
        # 调试时可以改小（例如 600）来测试“前方距离不够，拒绝往前飞”。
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

    def rotate_counterclockwise(self, x):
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