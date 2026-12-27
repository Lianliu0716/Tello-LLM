# LLM backend: "gemini" or "ollama"
LLM_PROVIDER = "ollama"

# Gemini cloud model name
GEMINI_MODEL = "gemini-3.5-flash-lite"

# Ollama model name (used when LLM_PROVIDER = "ollama").
# Which Ollama server is used comes from OLLAMA_HOST in .env:
#   OLLAMA_HOST=http://<server address>   -> a remote server, e.g. a shared server over Tailscale
#   (not set)                            -> the Ollama on this computer, http://localhost:11434
# "qwen3.8:27b" is on the shared server (it also understands images);
# "qwen3:1.7b" is the small model for a local Ollama.
LLM_MODEL = "qwen3.8:27b"

# Longest wait for an answer from the Ollama server, in seconds. A shared server can be busy
# (requests wait their turn) or the connection can drop; without a limit the drone would hover
# and wait forever. After this, the command is dropped and the drone keeps hovering.
OLLAMA_TIMEOUT_S = 20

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

# Practice mode: the drone never takes off or moves; its camera and sensors still work.
# The program decides as usual, but prints each move ("move forward 50 cm") for you to do by
# hand, holding the drone; press Enter when done and it looks at the new view. Use it to try
# camera-guided flying ("fly to the lamp") without risk. Typing s, or pressing l / x in the
# window, stops the current command.
DRY_RUN = False

# Whether to connect to a real Tello drone. Set to False to use the local simulator for debugging.
USE_REAL_DRONE = False

# True : Send all user inputs to the LLM for interpretation.
# False: Try parsing direct commands first (e.g. "takeoff", "move forward 50") and fall back
#        to the LLM only if parsing fails. Saves latency for simple commands.
ALWAYS_USE_LLM = False

# --- Voice input ---
# True : Hold VOICE_PTT_KEY (or press [Enter] on an empty line) in main.py to record a voice
#        command. With LLM_PROVIDER = "gemini" it goes to Gemini; with "ollama" it is first
#        turned into text (see SPEECH_TO_TEXT) and the Ollama model decides what to do.
# False: Text-only input.
ENABLE_VOICE = True

# Who writes down what you say when LLM_PROVIDER = "ollama" (the Ollama model cannot hear):
# "whisper": faster-whisper on this computer. No internet needed for this step, and about
#            2 s per command with "small". In our test with 7 Chinese/English commands it got
#            6 right, Gemini 3. Falls back to Gemini if Whisper fails and GEMINI_API_KEY is set.
# "gemini" : Gemini online (needs GEMINI_API_KEY in .env), about 1.2 s on a good connection.
# With LLM_PROVIDER = "gemini", Gemini always listens to the recording itself.
SPEECH_TO_TEXT = "whisper"

# Whisper model size: "small" (most accurate, ~2 s), "base" (~0.8 s, good English but poor
# Chinese) or "tiny" (fastest, many mistakes). Downloaded once, to ~/.cache/huggingface/hub/.
WHISPER_MODEL_SIZE = "small"

# Push-to-talk key: hold it on an empty prompt to record, release it to send.
# " " is the Space bar. Any single key works, but avoid "l" and "x" (land / E-STOP).
VOICE_PTT_KEY = " "

# Audio sample rate in Hz for microphone recording (16000 Hz is compact and clear for speech).
VOICE_SAMPLE_RATE = 16000

# --- Camera to the LLM (Ollama backend) ---
# True : every command sent to the Ollama model carries the current camera frame, so it can
#        answer "what do you see" or "fly to the lamp". Needs a model that understands images
#        (qwen3.8:27b does). Each image adds upload and reading time.
# False: text only.
SEND_CAMERA_FRAME = True

# Width in pixels the frame is shrunk to before sending (Tello frames are 960x720).
# Smaller is faster; 640 keeps enough detail to recognise furniture and doors.
CAMERA_FRAME_WIDTH = 640

# Automatic steps toward something the camera sees ("fly to the lamp"): after the drone
# moves, the program sends the new camera view and asks whether the command is done. If not,
# the model flies a little more, and so on, until it answers DONE. For plain commands
# ("go up 30") this check answers DONE at once and adds about half a second.
# AUTO_MAX_STEPS : how many new views it is shown after your command (0 turns this off).
# AUTO_STEP_MAX_CM: longest single move during those automatic steps, in cm.
# AUTO_STEP_MAX_DEG: largest single turn during those automatic steps.
# Pressing l (land), x (E-STOP) or talking in the video window stops the automatic steps.
AUTO_MAX_STEPS = 5
AUTO_STEP_MAX_CM = 50
# Largest single turn during those automatic steps, in degrees. Searching for a target in
# small turns gives the model a picture after each one. Commands you give ("turn right 90")
# are not limited.
AUTO_STEP_MAX_DEG = 45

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

# How far the front sensor can see, in cm (about 1 m). It reports "nothing within range"
# beyond that, so it cannot tell whether a long forward move is clear. Forward moves longer
# than FRONT_SENSOR_RANGE_CM - FRONT_SAFETY_MARGIN_CM (70 cm) are flown in shorter pieces,
# with a sensor check before each.
FRONT_SENSOR_RANGE_CM = 100

# Minimum clearance to keep in front of the drone after moving forward (cm).
# Forward moves are refused when front_distance < move_distance + FRONT_SAFETY_MARGIN_CM.
FRONT_SAFETY_MARGIN_CM = 30
