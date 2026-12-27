"""
Simple push-to-talk voice recording helper: the recording goes to Gemini or to Whisper.

Records 16 kHz mono 16-bit PCM audio in memory as WAV bytes so it can be sent
directly to Gemini, or to Whisper (speech_to_text.py), without saving temporary files.

Two ways to record:
- Hold-to-talk in the video window (video_streamer.py): exact key press/release events.
- Hold-to-talk in the terminal (read_command_or_voice): hold the push-to-talk key (Space by
  default) on an empty prompt, speak, and release the key to send.
- Enter-to-stop (record_voice_wav): press Enter on an empty prompt to start, Enter again to send.
"""
import io
import logging
import os
import queue
import sys
import time
import wave
from typing import Optional, Tuple

import numpy as np

# A terminal reports key presses but never key releases. While a key is held down, the
# terminal repeats it (after an initial delay, about 0.5 s with Windows' default keyboard
# settings, then roughly 30 times a second). The key counts as released once the repeats stop.
# Wait this long for the first repeat; it must be longer than the keyboard's repeat delay.
HOLD_INITIAL_WAIT_S = 0.75
# After repeats have started, this long without one means the key was released.
HOLD_REPEAT_GAP_S = 0.25
# Stop recording after this long even if the key still seems to be held (e.g. a stuck key).
HOLD_MAX_S = 15.0


def encode_wav(chunks, sample_rate: int, min_duration_s: float, min_rms: float) -> Optional[bytes]:
    """Join recorded chunks into WAV bytes, or return None if too short or silent."""
    if not chunks:
        print("   [Voice] Cancelled (no audio captured).", flush=True)
        return None

    audio = np.concatenate(chunks, axis=0)
    duration_s = len(audio) / float(sample_rate)
    if duration_s < min_duration_s:
        print(f"   [Voice] Ignored (too short: {duration_s:.2f}s).", flush=True)
        return None

    rms = float(np.sqrt(np.mean(audio.astype(np.float32) ** 2)))
    if rms < min_rms:
        print(
            f"   [Voice] Ignored (too quiet / silence, rms={rms:.1f}). Check mic input.",
            flush=True,
        )
        return None

    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)  # 16-bit PCM
        wf.setframerate(sample_rate)
        wf.writeframes(audio.tobytes())

    print(
        f"   [Voice] Captured {duration_s:.1f}s ({len(buf.getvalue()) // 1024} KB). Sending...",
        flush=True,
    )
    return buf.getvalue()


def load_sounddevice():
    try:
        import sounddevice as sd
        return sd
    except (ImportError, OSError) as e:
        logging.error(
            f"Voice input unavailable ({e}). Install it with: pip install sounddevice "
            "(on Linux/WSL PortAudio is also needed: conda install -c conda-forge portaudio alsa-plugins)"
        )
        return None


def record_voice_wav(
    sample_rate: int = 16000,
    min_duration_s: float = 0.3,
    min_rms: float = 30.0,
) -> Tuple[Optional[bytes], Optional[str]]:
    """
    Record from the default microphone until the user presses Enter.

    Returns (wav_bytes, override_text):
    - If the user types text before pressing Enter (e.g. 'x' for E-STOP or 'l' for land),
      recording is cancelled immediately and (None, typed_text) is returned so safety
      commands execute without delay.
    - Otherwise returns (wav_bytes, None), or (None, None) if too short/silent/failed.
    """
    sd = load_sounddevice()
    if sd is None:
        return None, None

    chunks = []

    def _callback(indata, frames, time_info, status):
        if status:
            logging.debug(f"Audio stream status: {status}")
        chunks.append(indata.copy())

    try:
        with sd.InputStream(
            samplerate=sample_rate,
            channels=1,
            dtype="int16",
            callback=_callback,
        ):
            typed = input("   [REC] Speaking... [Enter]=send | l=land | x=E-STOP: ").strip()
    except Exception as e:
        logging.error(
            f"Could not record from microphone: {e}. "
            "On macOS, ensure your terminal app has Microphone permission in System Settings."
        )
        return None, None

    if typed:
        logging.info(f"Recording cancelled; executing typed input: {typed!r}")
        return None, typed

    return encode_wav(chunks, sample_rate, min_duration_s, min_rms), None


def _read_key(fd: int) -> str:
    """Read one key press (one whole UTF-8 character) from a terminal in cbreak mode."""
    data = os.read(fd, 1)
    if not data:
        raise EOFError
    # A UTF-8 lead byte says how many continuation bytes follow (e.g. a Chinese character).
    extra = 3 if data[0] >= 0xF0 else 2 if data[0] >= 0xE0 else 1 if data[0] >= 0xC0 else 0
    if extra:
        data += os.read(fd, extra)
    return data.decode("utf-8", errors="ignore")


def _discard_pending(fd: int) -> None:
    import termios
    termios.tcflush(fd, termios.TCIFLUSH)


def _take_event(events: "queue.Queue") -> Optional[Tuple[Optional[str], Optional[bytes]]]:
    """Return a pending video-window event as (text, wav_bytes), or None if there is none."""
    try:
        kind, value = events.get_nowait()
    except queue.Empty:
        return None
    if kind == "voice":
        return None, value
    print(f"   [Window] {value}", flush=True)
    return value, None


def read_command_or_voice(
    prompt_label: str,
    sample_rate: int = 16000,
    ptt_key: Optional[str] = " ",
    min_duration_s: float = 0.3,
    min_rms: float = 30.0,
    events: Optional["queue.Queue"] = None,
) -> Tuple[Optional[str], Optional[bytes]]:
    """
    Show the prompt and read either a typed command or a hold-to-talk voice command.

    `events` is an optional queue fed by the video window (("text", str) or ("voice", wav_bytes)).
    While waiting for the first key, anything arriving there is returned as if typed or spoken here.
    `ptt_key=None` turns hold-to-talk off in the terminal (window events are still read).

    - Holding `ptt_key` on an empty prompt records from the microphone until the key is
      released, and returns (None, wav_bytes).
    - Any other first key starts an ordinary typed line, returned as (text, None).
      Enter on an empty prompt returns ("", None), which main.py treats as Enter-to-stop recording.
    - Pressing another key while holding to talk cancels the recording and returns that key as
      text right away, so 'x' (E-STOP) and 'l' (land) are never delayed.
    - Returns (None, None) when a recording was too short, silent, or failed.

    Falls back to plain input() when stdin is not a terminal (e.g. piped input).
    """
    if not sys.stdin.isatty():
        return input(prompt_label), None
    if events is not None:
        pending = _take_event(events)
        if pending is not None:
            return pending

    import select
    import termios
    import tty
    import readline  # gives the typed line arrow-key editing and lets us pre-fill the first key

    fd = sys.stdin.fileno()
    old_attrs = termios.tcgetattr(fd)
    sys.stdout.write(prompt_label)
    sys.stdout.flush()
    try:
        tty.setcbreak(fd)  # deliver keys one at a time, without echo; Ctrl+C still works
        while True:
            ready, _, _ = select.select([fd], [], [], 0.05)
            if ready:
                first = _read_key(fd)
                break
            if events is not None:
                pending = _take_event(events)
                if pending is not None:
                    print()
                    return pending
    finally:
        termios.tcsetattr(fd, termios.TCSADRAIN, old_attrs)

    if first == "\x04":  # Ctrl+D
        raise EOFError
    if first in ("\r", "\n"):
        print()
        return "", None
    if ptt_key is None or first != ptt_key:
        prefill = "" if first == "\x1b" else first  # ignore stray escape sequences (arrow keys)
        if first == "\x1b":
            _discard_pending(fd)
        readline.set_startup_hook(lambda: readline.insert_text(prefill))
        try:
            return input(""), None
        finally:
            readline.set_startup_hook(None)

    # --- Hold-to-talk ---
    sd = load_sounddevice()
    if sd is None:
        print()
        return None, None

    chunks = []

    def _callback(indata, frames, time_info, status):
        if status:
            logging.debug(f"Audio stream status: {status}")
        chunks.append(indata.copy())

    key_name = "Space" if ptt_key == " " else ptt_key
    print(f"\n   [REC] Recording... release [{key_name}] to send | l=land | x=E-STOP", flush=True)
    typed = None
    try:
        with sd.InputStream(samplerate=sample_rate, channels=1, dtype="int16", callback=_callback):
            tty.setcbreak(fd)
            started = time.time()
            repeating = False
            while time.time() - started < HOLD_MAX_S:
                wait = HOLD_REPEAT_GAP_S if repeating else HOLD_INITIAL_WAIT_S
                ready, _, _ = select.select([fd], [], [], wait)
                if not ready:
                    break  # repeats stopped: key released
                key = _read_key(fd)
                if key == ptt_key:
                    repeating = True
                elif key in ("\r", "\n"):
                    break  # Enter also sends
                else:
                    typed = key
                    break
            else:
                print(f"   [Voice] Reached the {HOLD_MAX_S:.0f}s limit; sending what was recorded.", flush=True)
    except Exception as e:
        logging.error(f"Could not record from microphone: {e}.")
        return None, None
    finally:
        termios.tcsetattr(fd, termios.TCSADRAIN, old_attrs)
        _discard_pending(fd)  # drop any leftover repeated key presses

    if typed is not None:
        logging.info(f"Recording cancelled; executing typed input: {typed!r}")
        return typed, None

    return None, encode_wav(chunks, sample_rate, min_duration_s, min_rms)
