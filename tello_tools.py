import logging
import re
from typing import Optional

from config import MAX_MOVE_CM, REQUIRE_FRONT_SENSOR, FRONT_SAFETY_MARGIN_CM

MIN_MOVE_CM = 20  # Tello 本身支持的最小移动距离

class DroneTools:
    """
    封装所有可供LLM调用的无人机控制工具。
    每个公开方法都是一个独立的、原子性的工具。
    """
    def __init__(self, tello_instance):
        self.tello = tello_instance

    def takeoff(self) -> str:
        """
        命令无人机从地面起飞。
        Commands the drone to take off from the ground.
        """
        try:
            # Tello SDK的takeoff是阻塞的，成功或失败后才会返回
            self.tello.takeoff()
            return "无人机已成功起飞。"
        except Exception as e:
            logging.error(f"起飞时发生错误: {e}")
            return f"起飞失败: {e}"

    def land(self) -> str:
        """
        命令无人机在地面降落。
        Commands the drone to land on the ground.
        """
        try:
            self.tello.land()
            return "无人机已成功降落。"
        except Exception as e:
            logging.error(f"降落时发生错误: {e}")
            return f"降落失败: {e}"

    def move(self, direction: str, distance_cm: int) -> str:
        """
        朝指定方向移动特定距离。
        Moves the drone in a specific direction for a certain distance.
        
        :param direction: 移动方向, 必须是 ['forward', 'back', 'left', 'right', 'up', 'down'] 中的一个。
        :param distance_cm: 移动距离（厘米）, 必须在 20 到 MAX_MOVE_CM（见 config.py）之间。
        往前飞之前会先读取前方测距感测器，距离不够会拒绝执行。
        """
        if direction not in ['forward', 'back', 'left', 'right', 'up', 'down']:
            return f"错误: 无效的方向 '{direction}'"
        # LLM 有时会把数字给成字符串或小数，统一转成整数；转不了就拒绝
        try:
            if isinstance(distance_cm, bool):
                raise ValueError
            distance_cm = int(float(distance_cm))
        except (TypeError, ValueError):
            return f"错误: 无效的距离 '{distance_cm}'，必须是整数（厘米）。"
        if not MIN_MOVE_CM <= distance_cm <= MAX_MOVE_CM:
            logging.warning(f"已拒绝移动指令: {direction} {distance_cm} cm 超出安全范围。")
            return (f"已拒绝执行: 距离 {distance_cm} cm 超出安全范围。"
                    f"单次移动必须在 {MIN_MOVE_CM} 到 {MAX_MOVE_CM} 厘米之间。")

        if direction == 'forward':
            refusal = self._check_front_clearance(distance_cm)
            if refusal:
                logging.warning(refusal)
                return refusal

        try:
            move_func = getattr(self.tello, f"move_{direction}")
            move_func(distance_cm)
            return f"已朝 {direction} 方向移动 {distance_cm} 厘米。"
        except Exception as e:
            logging.error(f"向 {direction} 移动时发生错误: {e}")
            return f"移动失败: {e}"

    def _read_front_distance_cm(self) -> Optional[int]:
        """
        读取前方测距感测器的距离（厘米）。读不到时返回 None。
        使用 Tello Talent (RoboMaster TT) 扩展模组的 `EXT tof?` 指令，回传格式为 "tof 1234"（毫米）。
        前方没有障碍物（超出量程）时感测器会回传约 8190，属于正常读数。
        """
        try:
            response = self.tello.send_read_command("EXT tof?")
        except Exception as e:
            logging.warning(f"读取前方测距感测器失败: {e}")
            return None
        match = re.fullmatch(r"\s*tof\s+(\d+)\s*", str(response))
        if not match:
            logging.warning(f"前方测距感测器回传无法解析: {response!r}")
            return None
        return int(match.group(1)) // 10

    def _check_front_clearance(self, distance_cm: int) -> Optional[str]:
        """往前飞之前检查前方距离。可以飞返回 None，否则返回拒绝原因。"""
        front_cm = self._read_front_distance_cm()
        if front_cm is None:
            if REQUIRE_FRONT_SENSOR:
                return ("已拒绝执行: 读不到前方测距感测器，无法确认前方是否安全，"
                        "所以不往前飞。（一般的 Tello 没有前方感测器；"
                        "若确定要在没有前方保护的情况下飞行，请把 config.py 的 "
                        "REQUIRE_FRONT_SENSOR 改为 False。）")
            logging.warning("读不到前方测距感测器，在没有前方避障保护的情况下往前飞。")
            return None
        needed_cm = distance_cm + FRONT_SAFETY_MARGIN_CM
        if front_cm < needed_cm:
            return (f"已拒绝执行: 前方障碍物距离只有 {front_cm} cm，"
                    f"往前飞 {distance_cm} cm 至少需要 {needed_cm} cm"
                    f"（含 {FRONT_SAFETY_MARGIN_CM} cm 安全距离）。")
        return None

    def rotate(self, direction: str, degrees: int) -> str:
        """
        顺时针或逆时针旋转无人机。
        Rotates the drone clockwise or counter-clockwise.
        
        :param direction: 旋转方向, 必须是 ['clockwise', 'counter_clockwise'] 中的一个。
        :param degrees: 旋转角度（度）, 必须在 1 到 360 之间。
        """
        if direction not in ['clockwise', 'counter_clockwise']:
            return f"错误: 无效的旋转方向 '{direction}'"
        if not 1 <= degrees <= 360:
            return f"错误: 无效的角度 {degrees}. 角度必须在 1 到 360 度之间。"
            
        try:
            if direction == 'clockwise':
                self.tello.rotate_clockwise(degrees)
            else:
                self.tello.rotate_counterclockwise(degrees)
            return f"已向 {direction} 方向旋转 {degrees} 度。"
        except Exception as e:
            logging.error(f"旋转时发生错误: {e}")
            return f"旋转失败: {e}"

    def get_battery(self) -> str:
        """
        获取无人机当前电量百分比。
        Gets the current battery percentage of the drone.
        """
        try:
            battery_level = self.tello.get_battery()
            return f"无人机当前电量为 {battery_level}%。"
        except Exception as e:
            logging.error(f"获取电量时发生错误: {e}")
            return f"获取电量失败: {e}"

    def emergency_stop(self) -> str:
        """
        立即停止无人机所有电机。仅在紧急情况下使用。
        Immediately stops all motors of the drone. Use in case of emergency.
        """
        try:
            self.tello.emergency()
            return "紧急停止已激活！所有电机已关闭。"
        except Exception as e:
            logging.error(f"执行紧急停止时发生错误: {e}")
            return f"紧急停止失败: {e}"