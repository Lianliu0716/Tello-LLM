import json
import logging
import socket
import traceback
import os
import re
import sys
import time
import threading
from typing import Union

from config import (LLM_PROVIDER, GEMINI_MODEL, LLM_MODEL, LLM_THINK, LLM_KEEP_ALIVE,
                    TELLO_COMMAND_TIMEOUT, SHOW_VIDEO_STREAM, USE_REAL_DRONE,
                    ALWAYS_USE_LLM, KEEPALIVE_INTERVAL, TELLO_IP,
                    ENABLE_VOICE, VOICE_SAMPLE_RATE, VOICE_PTT_KEY,
                    SEND_CAMERA_FRAME, CAMERA_FRAME_WIDTH, AUTO_MAX_STEPS, AUTO_STEP_MAX_CM, AUTO_STEP_MAX_DEG,
                    SPEECH_TO_TEXT, WHISPER_MODEL_SIZE, DRY_RUN, OLLAMA_TIMEOUT_S)
from tello_tools import DroneTools
from video_streamer import VideoStreamer
from llm_tools import tools_definitions
from voice_input import record_voice_wav, read_command_or_voice

from dotenv import load_dotenv
# .env (never committed) holds GEMINI_API_KEY and OLLAMA_HOST.
load_dotenv(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".env"))

if LLM_PROVIDER == "gemini" or ENABLE_VOICE:
    # With the Ollama backend, Gemini is still used for one thing: turning a voice recording
    # into text, because the Ollama model cannot listen to audio.
    try:
        from google import genai
        from google.genai import types
    except ImportError:
        if LLM_PROVIDER == "gemini":
            raise
        genai = types = None
else:
    genai = types = None
if LLM_PROVIDER != "gemini":
    import ollama
    # OLLAMA_HOST in .env points at a remote Ollama server (e.g. a shared one, over
    # Tailscale). Without it, the Ollama running on this computer is used.
    OLLAMA_HOST = os.getenv("OLLAMA_HOST") or "http://localhost:11434"
    ollama_client = ollama.Client(host=OLLAMA_HOST, timeout=OLLAMA_TIMEOUT_S)

# --- Select real Tello or MockTello based on config ---
if USE_REAL_DRONE:
    from djitellopy import Tello
else:
    from mock_tello import MockTello as Tello

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
# djitellopy prints every message through its own handler and then passes it on to the root
# logger configured above, so each line appeared twice. Keep only djitellopy's own output.
logging.getLogger('djitellopy').propagate = False
# The HTTP client used by ollama / google-genai logs one line per request; that is noise here.
logging.getLogger('httpx').setLevel(logging.WARNING)
logging.getLogger('httpx2').setLevel(logging.WARNING)

# Clear proxy environment variables
for proxy in ['http_proxy', 'https_proxy', 'all_proxy', 'ALL_PROXY']:
    if proxy in os.environ:
        os.environ[proxy] = ''


# Every command sent to the drone must hold this lock, so that a keepalive query and a flight
# command are never sent at the same time and cannot read each other's reply.
drone_lock = threading.Lock()

PTT_KEY_NAME = "Space" if VOICE_PTT_KEY == " " else VOICE_PTT_KEY

# Cap Gemini conversation history to the most recent items (~2-3 turns) so latency stays flat.
MAX_GEMINI_HISTORY = 8
GEMINI_TIMEOUT_MS = 12_000  # Minimum allowed by Gemini API is 10s; 12s prevents hanging on mobile networks


def send_udp_direct(command: str, repeats: int = 3):
    """
    Send a raw SDK command ('land' or 'emergency') directly over UDP to TELLO_IP:8889,
    bypassing djitellopy and drone_lock for guaranteed fast safety shutdown.
    """
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        for _ in range(repeats):
            sock.sendto(command.encode("utf-8"), (TELLO_IP, 8889))
            time.sleep(0.05)
    except OSError as e:
        logging.error(f"Direct UDP '{command}' failed: {e}")
    finally:
        sock.close()


def trim_gemini_history(contents: list, max_items: int = MAX_GEMINI_HISTORY) -> list:
    """Keep only the most recent turns, always starting on a clean non-tool user turn."""
    if len(contents) <= max_items:
        return contents
    trimmed = contents[-max_items:]
    while trimmed:
        first = trimmed[0]
        is_func_resp = any(
            getattr(p, 'function_response', None) is not None
            for p in (first.parts or [])
        )
        if first.role == 'user' and not is_func_resp:
            break
        trimmed.pop(0)
    return trimmed


def trim_ollama_history(messages: list, max_items: int = MAX_GEMINI_HISTORY) -> list:
    """
    Keep the system prompt plus the most recent turns, starting on a user message, and keep
    the camera image only in the newest user message: images are large, and every image left
    in the history would be sent to the server again with each new command.
    """
    system, rest = messages[:1], messages[1:]
    if len(rest) > max_items:
        rest = rest[-max_items:]
        while rest and rest[0].get('role') != 'user':
            rest.pop(0)
    for message in rest:
        if isinstance(message, dict) and message.get('images'):
            message.pop('images')
            message['content'] = f"{message.get('content', '')} [camera image was attached]"
    return system + rest


def transcribe_with_gemini(gemini_client, audio_bytes: bytes) -> str:
    """
    Turn a voice recording into text with Gemini, for the Ollama backend (which cannot hear).
    Returns the words spoken, or "" when there was no clear speech.
    """
    response = gemini_client.models.generate_content(
        model=GEMINI_MODEL,
        contents=[types.Content(role='user', parts=[
            types.Part.from_bytes(data=audio_bytes, mime_type='audio/wav'),
            types.Part.from_text(
                text='This is a spoken command for a drone. Write down exactly the words spoken, '
                     'in the language spoken, and nothing else. If there is no clear speech, '
                     'reply with exactly: [unclear]'),
        ])],
    )
    text = extract_gemini_text(response).strip().strip('"')
    return "" if not text or "[unclear]" in text.lower() else text


def land_now():
    """
    Window key l on the real drone: "stop" (hover, accepted at any time by SDK 2.0 drones such
    as the RoboMaster TT) and then "land", sent straight over UDP so that a running move or a
    slow LLM answer does not delay the landing.
    """
    send_udp_direct("stop", repeats=1)
    time.sleep(0.3)
    send_udp_direct("land", repeats=3)


def keepalive_loop(tello, stop_event: threading.Event):
    """
    While the drone is flying, query its battery every KEEPALIVE_INTERVAL seconds.

    A Tello lands by itself if it receives no command for 15 seconds while airborne. The main
    loop sends nothing while it waits for the user to type or for the LLM to respond, so this
    background thread periodically sends a query that does not move the drone, which resets
    that timer.
    """
    tello_logger = logging.getLogger('djitellopy')
    failures = 0
    while not stop_event.wait(KEEPALIVE_INTERVAL):
        if not tello.is_flying:
            failures = 0
            continue
        with drone_lock:
            if stop_event.is_set() or not tello.is_flying:
                continue
            # Temporarily raise djitellopy's log level and shrink timeout/retries so a
            # dropped keepalive packet holds drone_lock for at most ~2s (not 4 x 15s = 60s).
            previous_level = tello_logger.level
            previous_timeout = getattr(tello, "RESPONSE_TIMEOUT", None)
            previous_retry = getattr(tello, "retry_count", None)
            tello_logger.setLevel(logging.WARNING)
            if previous_timeout is not None:
                tello.RESPONSE_TIMEOUT = 2
            if previous_retry is not None:
                tello.retry_count = 0
            try:
                tello.send_read_command("battery?")
                failures = 0
            except Exception as e:
                failures += 1
                # Warn only on the first failure and then every 5th one, to avoid flooding.
                if failures == 1 or failures % 5 == 0:
                    logging.warning(f"Keepalive query failed (attempt {failures}): {e}")
            finally:
                if previous_timeout is not None:
                    tello.RESPONSE_TIMEOUT = previous_timeout
                if previous_retry is not None:
                    tello.retry_count = previous_retry
                tello_logger.setLevel(previous_level)


# Only tools that are declared to the LLM may be called by it. Without this check a reply
# naming any other attribute of DroneTools (for example a private helper) would be executed.
ALLOWED_TOOLS = {tool['function']['name'] for tool in tools_definitions}

# Spellings of movement and rotation directions accepted by the direct-command parser.
MOVE_DIRECTION_ALIASES = {
    'forward': 'forward',
    'forwards': 'forward',
    'ahead': 'forward',
    'back': 'back',
    'backward': 'back',
    'backwards': 'back',
    'left': 'left',
    'right': 'right',
    'up': 'up',
    'down': 'down',
}
ROTATE_DIRECTION_ALIASES = {
    'clockwise': 'clockwise',
    'cw': 'clockwise',
    'right': 'clockwise',
    'counter_clockwise': 'counter_clockwise',
    'counterclockwise': 'counter_clockwise',
    'counter-clockwise': 'counter_clockwise',
    'ccw': 'counter_clockwise',
    'left': 'counter_clockwise',
}
UNIT_WORDS = {'cm', 'deg', 'degree', 'degrees', '°'}


def normalize_direct_command(parts: list) -> list:
    """
    Tidy up a typed "move" / "rotate" command so that small variations are still executed
    directly instead of being handed to the (much slower) LLM.

    Accepted variations: "rotate counter clockwise 90" (two words), "rotate cw 90" /
    "rotate ccw 90" / "rotate left 90" / "rotate right 90", "move backward 30",
    a trailing unit word ("move left 30 cm"), and a unit glued to the number ("30cm", "90°").
    """
    parts = list(parts)
    if parts[0] == 'move' and len(parts) >= 2:
        parts[1] = MOVE_DIRECTION_ALIASES.get(parts[1], parts[1])
    if parts[0] == 'rotate':
        if len(parts) >= 3 and parts[1] == 'counter' and parts[2] == 'clockwise':
            parts[1:3] = ['counter_clockwise']
        if len(parts) >= 2:
            parts[1] = ROTATE_DIRECTION_ALIASES.get(parts[1], parts[1])
    if len(parts) == 4 and parts[3] in UNIT_WORDS:
        parts.pop()
    if len(parts) == 3:
        number_with_unit = re.fullmatch(r'(\d+)(cm|deg|degrees?|°)?', parts[2])
        if number_with_unit:
            parts[2] = number_with_unit.group(1)
    return parts


def extract_tool_calls(message) -> list:
    """
    Return the tool calls contained in an Ollama LLM reply as (name, arguments) pairs.

    Normally they arrive in the structured `tool_calls` field. With thinking turned off,
    qwen3 often writes the call as JSON text in the message content instead, e.g.
    {"name": "rotate", "arguments": {"direction": "clockwise", "degrees": 90}},
    so that form is parsed as a fallback.
    """
    calls = []
    for tool_call in (message.get('tool_calls') or []):
        function = tool_call['function']
        calls.append((function['name'], dict(function['arguments'] or {})))
    if calls:
        return calls

    content = message.get('content') or ''
    decoder = json.JSONDecoder()
    start = content.find('{')
    while start != -1:
        try:
            obj, end = decoder.raw_decode(content, start)
        except json.JSONDecodeError:
            start = content.find('{', start + 1)
            continue
        if (isinstance(obj, dict) and isinstance(obj.get('name'), str)
                and isinstance(obj.get('arguments', {}), dict)):
            calls.append((obj['name'], obj.get('arguments') or {}))
        start = content.find('{', end)
    return calls


def discard_typed_ahead_input():
    """
    Throw away anything typed while the previous command was still running.

    Commands such as takeoff block for several seconds. Keys pressed during that time stay
    in the terminal's buffer and were glued to the front of the next command: typing
    "move forwa" during takeoff and then "move forward 30" produced the single line
    "move forwamove forward 30", which could not be parsed and was handed to the LLM.
    """
    try:
        import termios
        termios.tcflush(sys.stdin, termios.TCIFLUSH)
    except Exception:
        # Not a terminal (input is piped) or not a POSIX system: nothing to discard.
        pass


SYSTEM_PROMPT = (
    'You are a professional drone control assistant. You receive either typed text or spoken audio '
    'instructions from the user and call the appropriate tools to accurately control the drone. '
    'Safety & execution rules: '
    '1) Only call flight tools when the user\'s intent is clear and unambiguous. If a command is vague '
    '(such as just "go"), conversational chatter, unclear audio, or background noise, do NOT call any tool; '
    'briefly ask the user to clarify. '
    '2) Multi-step commands: If the user asks for multiple actions in one instruction (e.g., "move right 30 '
    'and then move up 30", or "take off and turn right 90 degrees"), you MUST emit ALL matching tool calls '
    'in exact order in the SAME single response—do not wait for another turn. '
    '3) Only call emergency_stop if the user explicitly says "emergency stop" or "kill motors"; '
    'for normal stopping or landing, use land. '
    '4) Keep responses concise, in the language the user speaks. '
    'Camera: a user message may come with the current image from the drone\'s front camera. '
    'When the user refers to something that can be seen (e.g. "fly to the lamp", "what do you see", '
    '"go through the door"), use the image to decide the direction and the distance, and keep each '
    'move small (20-100 cm), because you only see one picture per command. If the target is not in '
    'the image, rotate (at most 45 degrees at a time) to look for it, or say that you cannot see it. '
    'If the user only asks what you '
    'see, answer in words and call no tool.'
)


def extract_gemini_text(response) -> str:
    """Safely extract text parts from a Gemini response without triggering non-text part warnings."""
    if not response.candidates or not response.candidates[0].content:
        return ""
    texts = [
        part.text.strip()
        for part in (response.candidates[0].content.parts or [])
        if getattr(part, 'text', None)
    ]
    return " ".join(t for t in texts if t)


def join_transcripts(parts: list) -> Union[str, None]:
    """
    Combine the `transcript` values Gemini put in each tool call of one voice command.

    Usually every call carries the same full sentence. Sometimes Gemini gives each call only
    its own piece ("take off", "go up 40", ...); showing just the first piece would hide what
    else it heard, so the pieces are joined in order instead.
    """
    if not parts:
        return None
    longest = max(parts, key=len)
    if all(p.lower() in longest.lower() for p in parts):
        return longest
    return " / ".join(parts)


def build_gemini_tools(include_transcript: bool = False):
    """
    Convert tools_definitions from llm_tools.py into Gemini FunctionDeclaration objects.

    When include_transcript=True (used for voice inputs), each tool declaration adds a
    required `transcript` string field so Gemini reliably returns the verbatim speech
    transcription in the same single API call without adding extra latency.
    """
    declarations = []
    for item in tools_definitions:
        fn = item['function']
        orig_params = fn.get('parameters') or {}
        properties = dict(orig_params.get('properties') or {})
        required = list(orig_params.get('required') or [])

        if include_transcript:
            properties['transcript'] = {
                'type': 'string',
                'description': ('Exact verbatim transcription of EVERYTHING the user said in the audio: '
                                'the whole sentence, not only the part for this action. '
                                'Use the same full text in every tool call.'),
            }
            if 'transcript' not in required:
                required.append('transcript')

        kwargs = {'name': fn['name'], 'description': fn['description']}
        if properties:
            params_schema = {'type': 'object', 'properties': properties}
            if required:
                params_schema['required'] = required
            kwargs['parameters_json_schema'] = params_schema
        declarations.append(types.FunctionDeclaration(**kwargs))
    return [types.Tool(function_declarations=declarations)]


def format_tool_call(func_name: str, args: dict) -> str:
    """Format a tool invocation cleanly for console display, e.g. move(direction='right', distance_cm=20)."""
    arg_str = ", ".join(f"{k}={v!r}" for k, v in args.items())
    return f"{func_name}({arg_str})"


def warm_up_llm():
    """
    Get the Ollama model ready before the first command needs it.

    The first request after a pause took about 7 seconds, while the drone hovered and
    waited: the model had to be loaded into memory and had to read the system prompt and
    the tool definitions for the first time. Sending one throw-away request with the same
    system prompt and tools pays both costs at startup instead. Its answer is discarded and
    no tool is executed. LLM_KEEP_ALIVE keeps the model loaded between commands.
    """
    if LLM_PROVIDER != "ollama":
        return
    try:
        started = time.time()
        ollama_client.chat(
            model=LLM_MODEL,
            messages=[{'role': 'system', 'content': SYSTEM_PROMPT},
                      {'role': 'user', 'content': 'battery'}],
            tools=tools_definitions,
            think=LLM_THINK,
            keep_alive=LLM_KEEP_ALIVE
        )
        logging.info(f"LLM '{LLM_MODEL}' is loaded and ready ({time.time() - started:.1f}s).")
    except Exception as e:
        logging.warning(f"Could not reach the LLM at startup: {e}. Typed direct commands still work. "
                        "If this is the remote server, check the internet connection and Tailscale "
                        "(python utils/net_check.py).")


def try_direct_command_execution(prompt: str, drone_tools: DroneTools) -> Union[str, None]:
    prompt = prompt.strip().lower()
    parts = prompt.split()
    if not parts:
        return None
    command = parts[0]
    if command in ("move", "rotate"):
        parts = normalize_direct_command(parts)
    try:
        if command in ["x", "!", "estop", "emergency", "kill", "emergency_stop"]:
            if len(parts) == 1:
                return drone_tools.emergency_stop()
        if command in ["l", "land"]:
            if len(parts) == 1:
                return drone_tools.land()
        if command in ["takeoff", "get_battery"]:
            if len(parts) == 1:
                tool_func = getattr(drone_tools, command)
                return tool_func()
            else:
                logging.warning(f"Command '{command}' takes no arguments.")
                return None
        elif command == "move":
            if len(parts) == 3:
                direction = parts[1]
                distance = int(parts[2])
                return drone_tools.move(direction, distance)
            else:
                logging.warning("Invalid move syntax. Expected: move <direction> <distance>")
                return None
        elif command == "rotate":
            if len(parts) == 3:
                direction = parts[1]
                degrees = int(parts[2])
                return drone_tools.rotate(direction, degrees)
            else:
                logging.warning("Invalid rotate syntax. Expected: rotate <direction> <degrees>")
                return None
        else:
            return None
    except (ValueError, IndexError) as e:
        logging.warning(f"Direct command parsing failed: {e}. Falling back to LLM.")
        return None


def log_token_rate(response: dict, call_description: str):
    """Compute and log token generation speed from an Ollama response."""
    try:
        if 'eval_count' in response and 'eval_duration' in response and response['eval_duration'] > 0:
            eval_count = response['eval_count']
            duration_s = response['eval_duration'] / 1_000_000_000
            tokens_per_second = eval_count / duration_s
            GREEN = '\033[92m'
            ENDC = '\033[0m'

            logging.info(f"{GREEN}LLM performance ({call_description}): "
                         f"{eval_count} tokens in {duration_s:.2f}s "
                         f"-> {tokens_per_second:.2f} tokens/s{ENDC}")
        else:
            logging.info(f"LLM performance ({call_description}): token rate unavailable.")

    except Exception as e:
        logging.warning(f"Failed to calculate token rate: {e}")


def main():
    # The real drone is reached at config.TELLO_IP (direct mode and router mode use different
    # addresses); the simulator needs no address.
    tello = Tello(host=TELLO_IP) if USE_REAL_DRONE else Tello()
    video_streamer = None
    gemini_client = None
    keepalive_stop = threading.Event()
    may_be_airborne = False
    if USE_REAL_DRONE:
        logging.info("--- Mode: Real Drone ---")
    else:
        logging.info("--- Mode: Simulator ---")
    if not ALWAYS_USE_LLM:
        logging.info("--- Input Mode: Hybrid (direct commands first) ---")
    else:
        logging.info("--- Input Mode: LLM Only (all inputs sent to LLM) ---")
    if LLM_PROVIDER == "gemini":
        logging.info(f"--- LLM Backend: Gemini ({GEMINI_MODEL}) ---")
        if ENABLE_VOICE:
            logging.info(f"--- Voice Input: Enabled (hold [{PTT_KEY_NAME}] to talk, release to send; or [Enter] on an empty line) ---")
    else:
        logging.info(f"--- LLM Backend: Ollama ({LLM_MODEL}) at {OLLAMA_HOST} ---")

    try:
        logging.info("Connecting to Tello drone...")
        tello.connect()
        tello.set_speed(30)
        if USE_REAL_DRONE:
            tello.RESPONSE_TIMEOUT = TELLO_COMMAND_TIMEOUT
        logging.info("Connected successfully!")
        logging.info(f"Drone battery: {tello.get_battery()}%")
        tello.streamon()
        # Voice: the Gemini backend listens to the recording itself. The Ollama model cannot,
        # so the recording is first turned into text, by Whisper on this computer
        # (SPEECH_TO_TEXT = "whisper") or by Gemini; Gemini is also the fallback for Whisper.
        gemini_available = genai is not None and bool(os.environ.get("GEMINI_API_KEY"))
        whisper = None
        if ENABLE_VOICE and LLM_PROVIDER != "gemini" and SPEECH_TO_TEXT == "whisper":
            from speech_to_text import WhisperTranscriber
            whisper = WhisperTranscriber(WHISPER_MODEL_SIZE)  # loads in the background
        voice_enabled = ENABLE_VOICE and (
            (LLM_PROVIDER == "gemini" and genai is not None) or whisper is not None or gemini_available)
        if ENABLE_VOICE and not voice_enabled:
            logging.warning("Voice input is off: set SPEECH_TO_TEXT = \"whisper\" in config.py, "
                            "or put GEMINI_API_KEY in .env.")
        elif voice_enabled and LLM_PROVIDER != "gemini":
            writer = f"Whisper '{WHISPER_MODEL_SIZE}' on this computer" if whisper else "Gemini"
            logging.info(f"--- Voice Input: Enabled ({writer} writes down what you say, "
                         f"then {LLM_MODEL} decides) ---")
        video_streamer = VideoStreamer(
            tello, voice_enabled=voice_enabled, sample_rate=VOICE_SAMPLE_RATE, ptt_key=VOICE_PTT_KEY,
            # Real drone: E-STOP from the video window goes out at once, even mid-command.
            on_emergency=(lambda: send_udp_direct("emergency", repeats=3)) if USE_REAL_DRONE else None,
            on_land=land_now if USE_REAL_DRONE and not DRY_RUN else None)
        video_streamer.start()
        if SHOW_VIDEO_STREAM:
            logging.info(f"Video window started. In the window: hold [{PTT_KEY_NAME}] to talk, "
                         "c = capture, x = E-STOP, l = land, q = quit.")
        else:
            logging.info("Video stream running in background (display disabled).")
        def hand_move(instruction: str) -> bool:
            """Practice mode: show a move to do by hand; True once done, False if stopped."""
            print(f"\033[95m[Practice] Do this by hand: {instruction}\033[0m")
            text, audio = read_command_or_voice(
                "   Press Enter when done (s = stop this command): ",
                sample_rate=VOICE_SAMPLE_RATE, ptt_key=None, events=video_streamer.events)
            if audio is not None or (text or "").strip().lower() in ("s", "stop", "l", "x", "q", "quit"):
                print("\033[95m[Practice] Stopped.\033[0m")
                return False
            return True

        drone_tools = DroneTools(tello, video_streamer=video_streamer, dry_run=DRY_RUN, hand_move=hand_move)
        if DRY_RUN:
            logging.warning("=== PRACTICE MODE (DRY_RUN = True): the drone will NOT take off or move. "
                            "Each move is shown for you to do by hand. ===")
        threading.Thread(target=keepalive_loop, args=(tello, keepalive_stop), daemon=True).start()
        # Load the Ollama model in the background so the prompt is available immediately.
        threading.Thread(target=warm_up_llm, daemon=True).start()
        logging.info(f"Keepalive started: querying the drone every {KEEPALIVE_INTERVAL}s while flying, "
                     "to prevent automatic landing after 15s without a command.")
        messages = [{'role': 'system', 'content': SYSTEM_PROMPT}]
        gemini_tools_text = None
        gemini_tools_voice = None
        gemini_contents = []
        if LLM_PROVIDER == "gemini" or (voice_enabled and gemini_available):
            if not os.environ.get("GEMINI_API_KEY"):
                logging.error("GEMINI_API_KEY not found. Please check your .env file.")
            http_kwargs = {"timeout": GEMINI_TIMEOUT_MS}
            if hasattr(types, "HttpRetryOptions"):
                # Disable silent exponential-backoff retries (default 5 attempts can freeze
                # the terminal for 30-60s on a 429 rate limit or momentary signal drop).
                http_kwargs["retry_options"] = types.HttpRetryOptions(attempts=1)
            gemini_client = genai.Client(http_options=types.HttpOptions(**http_kwargs))
            gemini_tools_text = build_gemini_tools(include_transcript=False)
            gemini_tools_voice = build_gemini_tools(include_transcript=True)

        prompt_label = (
            f">>> Command (hold [{PTT_KEY_NAME}]=talk | [Enter]=speak | l=land | x=E-STOP | quit): "
            if voice_enabled
            else ">>> Command (l=land | x=E-STOP | quit): "
        )

        # --- Main interactive loop ---
        while video_streamer.running:
            discard_typed_ahead_input()
            # Reads the terminal (typing, or holding the push-to-talk key) and the video window.
            prompt, audio_bytes = read_command_or_voice(
                prompt_label, sample_rate=VOICE_SAMPLE_RATE,
                ptt_key=VOICE_PTT_KEY if voice_enabled else None,
                events=video_streamer.events)
            if prompt is None and audio_bytes is None:
                continue  # recording too short, silent, or failed
            if prompt is None:
                prompt = ""
            if prompt.strip().lower() in ['quit', 'exit']:
                break

            if audio_bytes is None and not prompt.strip():
                if not voice_enabled:
                    continue
                audio_bytes, override_text = record_voice_wav(sample_rate=VOICE_SAMPLE_RATE)
                if override_text:
                    prompt = override_text
                    if prompt.strip().lower() in ['quit', 'exit']:
                        break
                elif not audio_bytes:
                    continue

            if audio_bytes is None:
                direct_result = None
                cleaned = prompt.strip().lower()
                # Emergency stop and single-key land always bypass the LLM for safety.
                if cleaned in ["x", "!", "estop", "emergency", "kill", "emergency_stop"]:
                    if USE_REAL_DRONE:
                        send_udp_direct("emergency", repeats=3)
                        tello.is_flying = False
                        may_be_airborne = False
                        direct_result = "Emergency stop sent directly! All motors shut off."
                    else:
                        with drone_lock:
                            direct_result = drone_tools.emergency_stop()
                            may_be_airborne = False
                elif cleaned == "l":
                    acquired = drone_lock.acquire(timeout=0.5)
                    try:
                        if acquired:
                            direct_result = drone_tools.land()
                        elif USE_REAL_DRONE:
                            send_udp_direct("land", repeats=3)
                            tello.is_flying = False
                            direct_result = "Drone lock busy; sent direct UDP 'land'."
                        else:
                            direct_result = drone_tools.land()
                        if not tello.is_flying:
                            may_be_airborne = False
                    finally:
                        if acquired:
                            drone_lock.release()
                elif not ALWAYS_USE_LLM:
                    if cleaned == "takeoff" and not DRY_RUN:
                        may_be_airborne = True
                    with drone_lock:
                        direct_result = try_direct_command_execution(prompt, drone_tools)
                    if cleaned in ["land", "emergency_stop"] and not tello.is_flying:
                        may_be_airborne = False

                if direct_result:
                    logging.info(f"Direct command result: {direct_result}")
                    if LLM_PROVIDER == "gemini":
                        gemini_contents.append(
                            types.Content(
                                role='user',
                                parts=[types.Part.from_text(text=f"[Direct command] {prompt.strip()}")],
                            )
                        )
                        gemini_contents.append(
                            types.Content(
                                role='model',
                                parts=[types.Part.from_text(text=direct_result)],
                            )
                        )
                        gemini_contents = trim_gemini_history(gemini_contents)
                    else:
                        messages.append({'role': 'user', 'content': f"[Direct command] {prompt.strip()}"})
                        messages.append({'role': 'assistant', 'content': direct_result})
                    continue

                logging.info("Not a direct command; forwarding to LLM...")

            try:
                if LLM_PROVIDER == "gemini":
                    if audio_bytes is not None:
                        user_content = types.Content(
                            role='user',
                            parts=[
                                types.Part.from_bytes(data=audio_bytes, mime_type='audio/wav'),
                                types.Part.from_text(
                                    text='Listen to this spoken drone command. '
                                         'If clear, call the matching tool(s) and put the complete sentence you heard in `transcript` '
                                         '(the full sentence in every call, even when it is split into several actions). '
                                         'If unclear, silent, or ambiguous, reply with `Transcript: "<what you heard>"` '
                                         'and ask the user to repeat without calling any tool.'
                                ),
                            ],
                        )
                        active_tools = gemini_tools_voice
                    else:
                        user_content = types.Content(
                            role='user',
                            parts=[types.Part.from_text(text=prompt)],
                        )
                        active_tools = gemini_tools_text
                    gemini_contents = trim_gemini_history(gemini_contents)
                    gemini_contents.append(user_content)
                    started = time.time()
                    try:
                        response = gemini_client.models.generate_content(
                            model=GEMINI_MODEL,
                            contents=gemini_contents,
                            config=types.GenerateContentConfig(
                                system_instruction=SYSTEM_PROMPT,
                                tools=active_tools,
                                automatic_function_calling=types.AutomaticFunctionCallingConfig(disable=True),
                            ),
                        )
                    except Exception:
                        gemini_contents.pop()
                        raise

                    logging.info(f"Gemini ({GEMINI_MODEL}) latency: {time.time() - started:.2f}s")

                    # Extract voice transcript (if any) and clean args before displaying/executing.
                    heard_parts = []
                    parsed_calls = []
                    for fc in (response.function_calls or []):
                        call_args = dict(fc.args or {})
                        t_val = str(call_args.pop('transcript', '') or '').strip()
                        if t_val and t_val not in heard_parts:
                            heard_parts.append(t_val)
                        parsed_calls.append((fc.name, call_args))
                    heard_text = join_transcripts(heard_parts)

                    # Replace raw audio bytes in history with text so future turns stay small
                    # and Gemini remembers what was spoken.
                    if audio_bytes is not None:
                        placeholder = f"[Voice] {heard_text}" if heard_text else "[Spoken voice command]"
                        gemini_contents[-1] = types.Content(
                            role='user',
                            parts=[types.Part.from_text(text=placeholder)],
                        )

                    has_model_content = bool(
                        response.candidates
                        and response.candidates[0].content
                        and response.candidates[0].content.parts
                    )
                    if has_model_content:
                        gemini_contents.append(response.candidates[0].content)
                    else:
                        # Keep user/model turns balanced if the model returned an empty candidate.
                        gemini_contents.pop()

                    CYAN = '\033[96m'
                    YELLOW = '\033[93m'
                    ENDC = '\033[0m'

                    if heard_text:
                        print(f"{CYAN}[Voice -> Text] {heard_text}{ENDC}")

                    reply_text = extract_gemini_text(response)
                    if reply_text:
                        print(f"{CYAN}[LLM] {reply_text}{ENDC}")

                    if not parsed_calls:
                        if not reply_text:
                            logging.info("LLM returned no action or message.")
                        continue

                    cmd_summary = " -> ".join(format_tool_call(name, a) for name, a in parsed_calls)
                    print(f"{YELLOW}[Generated Cmd] {cmd_summary}{ENDC}")

                    tool_parts = []
                    result_summaries = []
                    aborted_remaining = False
                    for idx, (func_name, args) in enumerate(parsed_calls):
                        if aborted_remaining:
                            result = f"Skipped '{func_name}' because a previous step failed."
                            logging.warning(result)
                            result_summaries.append(result)
                            tool_parts.append(
                                types.Part.from_function_response(
                                    name=func_name,
                                    response={'result': result},
                                )
                            )
                            continue

                        if idx > 0:
                            # Brief pause between chained actions so Tello finishes stabilizing.
                            time.sleep(0.5)

                        logging.info(f"LLM calling tool: `{func_name}` with args: {args}")
                        if func_name in ALLOWED_TOOLS:
                            tool_func = getattr(drone_tools, func_name)
                            if func_name == "takeoff" and not DRY_RUN:
                                may_be_airborne = True
                            try:
                                with drone_lock:
                                    result = tool_func(**args)
                                logging.info(f"Tool result: {result}")
                                if func_name in ["land", "emergency_stop"] and not tello.is_flying:
                                    may_be_airborne = False
                            except TypeError as te:
                                result = f"Error: invalid arguments for '{func_name}': {te}"
                                logging.error(result)
                        else:
                            result = f"Error: unknown tool '{func_name}'."
                            logging.error(f"Error: LLM attempted to call unknown tool '{func_name}'")

                        lower_res = result.lower()
                        if ("failed" in lower_res or "refused" in lower_res
                                or lower_res.startswith("error")):
                            aborted_remaining = True

                        result_summaries.append(result)
                        tool_parts.append(
                            types.Part.from_function_response(
                                name=func_name,
                                response={'result': result},
                            )
                        )
                    # Gemini API only accepts 'user' and 'model' roles (not 'tool').
                    # Follow the function_response user turn with a concise model turn so
                    # the next user command strictly alternates user -> model -> user.
                    gemini_contents.append(types.Content(role='user', parts=tool_parts))
                    gemini_contents.append(
                        types.Content(
                            role='model',
                            parts=[types.Part.from_text(text=" ".join(result_summaries))],
                        )
                    )
                    gemini_contents = trim_gemini_history(gemini_contents)

                else:
                    CYAN = '\033[96m'
                    YELLOW = '\033[93m'
                    ENDC = '\033[0m'
                    if audio_bytes is not None:
                        prompt = None
                        if whisper is not None:
                            started = time.time()
                            try:
                                prompt, language = whisper.transcribe(audio_bytes)
                                logging.info(f"Whisper speech-to-text ({language}) latency: "
                                             f"{time.time() - started:.2f}s")
                            except Exception as e:
                                logging.error(f"Whisper failed: {e}"
                                              + ("; trying Gemini." if gemini_client else ""))
                        if prompt is None and gemini_client is not None:
                            started = time.time()
                            prompt = transcribe_with_gemini(gemini_client, audio_bytes)
                            logging.info(f"Gemini speech-to-text latency: {time.time() - started:.2f}s")
                        if not prompt:
                            print(f"{CYAN}[Voice] No clear speech heard. Please say it again.{ENDC}")
                            continue
                        print(f"{CYAN}[Voice -> Text] {prompt}{ENDC}")

                    goal = prompt
                    # Step 0 is the user's command. After the drone has moved, the program sends
                    # the new camera view and asks whether the command is done; if it asked to
                    # reach something that is not reached yet, the model answers with the next
                    # moves. Repeats up to AUTO_MAX_STEPS times. (The model was asked to call a
                    # "look again" tool itself first, but it rarely did, and the extra tool made
                    # it drop steps of plain commands.)
                    for step in range(AUTO_MAX_STEPS + 1):
                        if step == 0:
                            content = prompt
                        else:
                            content = (
                                f'[Check {step}/{AUTO_MAX_STEPS}] This is the new camera view after your moves. '
                                f'The user\'s command was: "{goal}". If that command is now fully done, reply '
                                'only DONE and call no tool. Plain commands such as take off, land, or '
                                'moving/rotating by a given amount are always done once executed. If the '
                                'command asks to reach or find something and it is not reached yet, call the '
                                f'next moves (each at most {AUTO_STEP_MAX_CM} cm, each turn at most '
                                f'{AUTO_STEP_MAX_DEG} degrees). If you cannot see the target, rotate to '
                                'search for it, or say that you cannot find it.'
                            )
                        user_message = {'role': 'user', 'content': content}
                        image = video_streamer.get_jpeg(CAMERA_FRAME_WIDTH) if SEND_CAMERA_FRAME else None
                        if image:
                            user_message['images'] = [image]
                        messages = trim_ollama_history(messages)
                        messages.append(user_message)
                        started = time.time()
                        try:
                            response = ollama_client.chat(
                                model=LLM_MODEL,
                                messages=messages,
                                tools=tools_definitions,
                                think=LLM_THINK,
                                keep_alive=LLM_KEEP_ALIVE
                            )
                        except Exception as e:
                            messages.pop()
                            if 'timeout' in type(e).__name__.lower() or 'timed out' in str(e).lower():
                                print(f"{CYAN}[LLM] The server did not answer within {OLLAMA_TIMEOUT_S} s "
                                      "(busy or connection lost). The drone keeps hovering: say the "
                                      f"command again, or press l to land.{ENDC}")
                                break
                            raise
                        logging.info(f"Ollama ({LLM_MODEL}) latency: {time.time() - started:.2f}s"
                                     f"{' (with camera image)' if image else ''}")
                        log_token_rate(response, "tool decision")

                        response_message = response['message']
                        messages.append(response_message)

                        tool_calls = extract_tool_calls(response_message)
                        reply_text = (response_message.get('content') or '').strip()
                        # The model may explain first and put DONE at the end ("... reached it. DONE").
                        if step > 0 and not tool_calls and re.search(r'\bDONE\b', reply_text):
                            remark = re.sub(r'\s*\bDONE\b\.?\s*', ' ', reply_text).strip()
                            if remark:
                                print(f"{CYAN}[LLM] {remark}{ENDC}")
                            print(f"{CYAN}[Auto] Command done.{ENDC}")
                            break
                        if reply_text and (not tool_calls or step > 0):
                            print(f"{CYAN}[LLM] {reply_text}{ENDC}")
                        if not tool_calls:
                            if not reply_text:
                                logging.info("LLM returned no action or message.")
                            break

                        cmd_summary = " -> ".join(format_tool_call(name, a) for name, a in tool_calls)
                        label = f"[Auto step {step}] " if step > 0 else ""
                        print(f"{YELLOW}{label}[Generated Cmd] {cmd_summary}{ENDC}")

                        aborted_remaining = False
                        for idx, (func_name, args) in enumerate(tool_calls):
                            if not aborted_remaining and not video_streamer.events.empty():
                                # A window key (l / x / q) or a new voice command arrived: stop here
                                # and let the main loop handle it.
                                logging.warning("New input from the window: stopping the remaining steps.")
                                aborted_remaining = True
                            if aborted_remaining:
                                result = f"Skipped '{func_name}' because a previous step failed or the user interrupted."
                                logging.warning(result)
                                messages.append({'role': 'tool', 'tool_name': func_name, 'content': result})
                                continue
                            if idx > 0:
                                # Brief pause between chained actions so Tello finishes stabilizing.
                                time.sleep(0.5)

                            try:
                                requested_cm = int(args.get('distance_cm') or 0)
                            except (TypeError, ValueError):
                                requested_cm = 0  # the move tool itself reports the bad value
                            if step > 0 and func_name == 'move' and requested_cm > AUTO_STEP_MAX_CM:
                                logging.info(f"Automatic step: move shortened from {args['distance_cm']} "
                                             f"to {AUTO_STEP_MAX_CM} cm.")
                                args = dict(args, distance_cm=AUTO_STEP_MAX_CM)
                            try:
                                requested_deg = int(float(args.get('degrees') or 0))
                            except (TypeError, ValueError):
                                requested_deg = 0  # the rotate tool itself reports the bad value
                            if step > 0 and func_name == 'rotate' and requested_deg > AUTO_STEP_MAX_DEG:
                                logging.info(f"Automatic step: turn reduced from {args['degrees']} "
                                             f"to {AUTO_STEP_MAX_DEG} degrees.")
                                args = dict(args, degrees=AUTO_STEP_MAX_DEG)

                            logging.info(f"LLM calling tool: `{func_name}` with args: {args}")
                            if func_name in ALLOWED_TOOLS:
                                tool_func = getattr(drone_tools, func_name)
                                if func_name == "takeoff" and not DRY_RUN:
                                    may_be_airborne = True
                                try:
                                    with drone_lock:
                                        result = tool_func(**args)
                                    logging.info(f"Tool result: {result}")
                                    if func_name in ["land", "emergency_stop"] and not tello.is_flying:
                                        may_be_airborne = False
                                except (TypeError, ValueError) as te:
                                    result = f"Error: invalid arguments for '{func_name}': {te}"
                                    logging.error(result)
                            else:
                                result = f"Error: unknown tool '{func_name}'."
                                logging.error(f"Error: LLM attempted to call unknown tool '{func_name}'")

                            lower_res = result.lower()
                            if ("failed" in lower_res or "refused" in lower_res
                                    or lower_res.startswith("error")):
                                aborted_remaining = True
                            messages.append({'role': 'tool', 'tool_name': func_name, 'content': result})
                        # Check the new view only after the drone actually moved, and only if
                        # nothing failed or interrupted the steps.
                        moved = any(name in ('takeoff', 'move', 'rotate') for name, _ in tool_calls)
                        if not (SEND_CAMERA_FRAME and moved and AUTO_MAX_STEPS > 0) or aborted_remaining:
                            break
                        if not video_streamer.events.empty() or not video_streamer.running:
                            logging.warning("New input from the window: automatic flight stopped.")
                            break
                        if not drone_tools.is_flying():
                            logging.warning("The drone is not flying: automatic flight stopped.")
                            break
                        if step == AUTO_MAX_STEPS:
                            print(f"{CYAN}[Auto] Reached the limit of {AUTO_MAX_STEPS} automatic checks; "
                                  f"hovering. Give a new command to continue.{ENDC}")
                            break
                        # The video lags a little behind the drone; wait for a settled picture.
                        time.sleep(1.0)

                # Skip asking the LLM to summarize the tool result: the action is already
                # complete and logged above, saving an extra round-trip. Tool outputs remain
                # in the conversation history for follow-up turns.

            except Exception as e:
                logging.error(f"Error communicating with LLM or executing tool: {e}")
                logging.error(traceback.format_exc())

    except (KeyboardInterrupt, SystemExit):
        logging.info("Program interrupted by user.")
    except Exception as e:
        logging.critical(f"Fatal error: {e}")
        logging.critical(traceback.format_exc())
    finally:
        logging.info("Running cleanup...")
        keepalive_stop.set()

        # ALWAYS land or emergency-stop the real drone FIRST, before stopping video_streamer
        # or closing clients, so a second Ctrl+C can never skip landing.
        if USE_REAL_DRONE and 'tello' in locals() and (tello.is_flying or may_be_airborne):
            logging.warning(
                "Drone may still be airborne; landing now (press Ctrl+C again for instant E-STOP)..."
            )
            try:
                acquired = drone_lock.acquire(timeout=0.5)
                try:
                    if acquired:
                        tello.land()
                    else:
                        logging.warning("Drone lock busy; sending direct UDP 'land'...")
                        send_udp_direct("land", repeats=3)
                    tello.is_flying = False
                finally:
                    if acquired:
                        drone_lock.release()
            except KeyboardInterrupt:
                logging.critical("Second Ctrl+C received! Firing direct UDP emergency stop!")
                send_udp_direct("emergency", repeats=3)
                tello.is_flying = False
            except Exception as e:
                logging.error(f"Auto-land failed ({e}); firing direct UDP emergency stop!")
                send_udp_direct("emergency", repeats=3)
                tello.is_flying = False

        try:
            if video_streamer and video_streamer.running:
                video_streamer.stop()
        except KeyboardInterrupt:
            pass

        if 'tello' in locals():
            try:
                tello.streamoff()
            except Exception as e:
                # Typically the drone has powered off or the Wi-Fi dropped, so the command
                # cannot be sent. Nothing is left to clean up on the drone in that case.
                logging.warning(f"Could not turn the video stream off (drone unreachable?): {e}")
                # Stop djitellopy from retrying the same command when the object is destroyed.
                tello.stream_on = False

        if gemini_client is not None:
            try:
                gemini_client.close()
            except Exception:
                pass

        logging.info("Program exited safely.")


if __name__ == "__main__":
    main()
