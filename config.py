# 本地模型名
LLM_MODEL = "qwen3:1.7b"

# Whether the model may "think" before answering. With thinking on, qwen3 takes roughly
# 5-10 seconds per command on this machine; with it off, about 1 second, and it picked the
# same tools in our tests. Keep it off for flying: a slow answer leaves the drone hovering.
LLM_THINK = False

# How long Ollama keeps the model in memory after a request. Loading it again takes several
# seconds, during which the drone would hover and wait, so keep it loaded for a whole session.
LLM_KEEP_ALIVE = "30m"

# IP address of the drone.
# Direct mode (computer connected to the TELLO-XXXXXX / RMTT-XXXXXX Wi-Fi): always "192.168.10.1".
# Router mode (drone joined to the home Wi-Fi): the address the router assigned to the drone,
#   which python utils/find_drone.py can find.
TELLO_IP = "192.168.10.1"

# Tello无人机的默认等待超时时间（秒）
TELLO_COMMAND_TIMEOUT = 15

# Keepalive interval in seconds. A Tello lands by itself after 15 seconds without a command
# while airborne, so the program queries the battery this often during flight.
# Must be well below 15.
KEEPALIVE_INTERVAL = 5

# 是否显示实时视频画面。在远程调试或无图形界面的环境下，请设置为 False
SHOW_VIDEO_STREAM = False

# 是否使用真实的Tello无人机。设置为 False 时，将使用模拟器进行调试，
USE_REAL_DRONE = False

# 设置为 True: 所有指令都将发送给LLM进行理解。
# 设置为 False: 程序会先尝试将用户输入作为直接指令（如 "takeoff", "move forward 50"）进行解析。
#              如果解析失败，才会调用LLM。这可以为简单指令节省时间。
ALWAYS_USE_LLM = False

# --- 安全限制 ---
# 单次移动的距离上限（厘米）。无论LLM给出多大的数字，超过此值的移动都会被拒绝。
# 建议保持在 50 到 100 之间；Tello 本身的最小移动距离是 20 厘米。
MAX_MOVE_CM = 100

# 往前飞之前是否必须先读到前方测距感测器的读数。
# True : 读不到前方距离（没有感测器或读取失败）就拒绝往前飞。
# False: 读不到时只发出警告，仍然往前飞（等于没有前方避障保护）。
# 注意：只有 Tello Talent (RoboMaster TT) 加装扩展模组才有前方测距感测器；
#       一般的 Tello / Tello EDU 只有朝下的测距，没有前方感测器。
REQUIRE_FRONT_SENSOR = True

# 往前飞完之后，前方至少还要留下的安全距离（厘米）。
# 前方距离 < 移动距离 + 此值 时，拒绝往前飞。
FRONT_SAFETY_MARGIN_CM = 30
