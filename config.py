# LLM backend: "gemini" or "ollama"
LLM_PROVIDER = "gemini"

# Gemini cloud model name
GEMINI_MODEL = "gemini-3.5-flash-lite"

# Local Ollama model name (used when LLM_PROVIDER = "ollama")
LLM_MODEL = "qwen3:1.7b"

# Whether the model may "think" before answering (Ollama). With thinking on, qwen3 takes roughly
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

# Default response timeout for Tello drone commands (seconds)
TELLO_COMMAND_TIMEOUT = 15

# Keepalive interval in seconds. A Tello lands by itself after 15 seconds without a command
# while airborne, so the program queries the battery this often during flight.
# Must be well below 15.
KEEPALIVE_INTERVAL = 5

# Whether to display the live video window (pygame). In it, hold the push-to-talk key to talk.
# Set to False in headless or remote setups.
SHOW_VIDEO_STREAM = True

# Whether to connect to a real Tello drone. Set to False to use the local simulator for debugging.
USE_REAL_DRONE = False

# True : Send all user inputs to the LLM for interpretation.
# False: Try parsing direct commands first (e.g. "takeoff", "move forward 50") and fall back
#        to the LLM only if parsing fails. Saves latency for simple commands.
ALWAYS_USE_LLM = False

# --- Voice input (Gemini multimodal audio) ---
# True : Hold VOICE_PTT_KEY (or press [Enter] on an empty line) in main.py to record a voice
#        command and send it to Gemini.
# False: Text-only input.
ENABLE_VOICE = True

# Push-to-talk key: hold it on an empty prompt to record, release it to send.
# " " is the Space bar. Any single key works, but avoid "l" and "x" (land / E-STOP).
VOICE_PTT_KEY = " "

# Audio sample rate in Hz for microphone recording (16000 Hz is compact and clear for speech).
VOICE_SAMPLE_RATE = 16000

# --- Safety limits ---
# Maximum distance for a single move (cm). Any larger value from the user or LLM is rejected.
# Recommended range: 50 to 100 cm; Tello's hardware minimum move distance is 20 cm.
MAX_MOVE_CM = 100

# Whether a valid front distance sensor reading is required before flying forward.
# True : Refuse to fly forward if the front sensor is missing or unreadable.
# False: Log a warning and still fly forward (disables front obstacle protection).
# Note : Only the Tello Talent (RoboMaster TT) with the expansion kit has a front ToF sensor;
#        standard Tello / Tello EDU drones only have a downward sensor.
REQUIRE_FRONT_SENSOR = True

# Minimum clearance to keep in front of the drone after moving forward (cm).
# Forward moves are refused when front_distance < move_distance + FRONT_SAFETY_MARGIN_CM.
FRONT_SAFETY_MARGIN_CM = 30
