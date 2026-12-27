"""
Compare speech-to-text: Gemini (online) against faster-whisper (runs on this computer).

You say a few drone commands into the microphone; each recording is turned into text by
Gemini and by Whisper models of different sizes, and the time each took is printed, so you
can see which is fast and accurate enough for flying. No drone is needed.

Usage (from the project folder, in the drone conda env):
    python utils/stt_benchmark.py              # record new commands
    python utils/stt_benchmark.py --reuse      # test the recordings saved last time again

Recordings are saved in result/stt/ (ignored by git).
The first run downloads the Whisper models (tiny ~75 MB, base ~140 MB, small ~460 MB).
"""
import argparse
import glob
import io
import os
import sys
import time
import wave

import numpy as np

PROJECT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT)

from dotenv import load_dotenv  # noqa: E402

load_dotenv(os.path.join(PROJECT, ".env"))

from config import GEMINI_MODEL, VOICE_SAMPLE_RATE  # noqa: E402
from voice_input import load_sounddevice  # noqa: E402

SAVE_DIR = os.path.join(PROJECT, "result", "stt")
WHISPER_SIZES = ["tiny", "base", "small"]

# Example sentences given to Whisper as a hint, one set per language: it then spells drone
# words (and units: 公分, not 公尺) the way these do.
WHISPER_HINT = {
    "en": ("Drone commands: take off, land, fly forward, back, left, right, up, down, turn right "
           "90 degrees, move back 20, go up 30 centimeters, fly to the lamp, what do you see."),
    "zh": "無人機指令：起飛，降落，往前飛五十公分，往後，往左，往右，上升三十公分，下降，右轉九十度，飛到檯燈，你看到什麼。",
}

SUGGESTED = [
    "Take off and go up 30",
    "Fly forward 50 centimeters",
    "Turn right 90 degrees, then move back 20",
    "Fly to the lamp",
    "What do you see?",
    "起飛，往前飛五十公分",
]


def record_until_enter(sd) -> bytes:
    """Record from the microphone until Enter is pressed; return WAV bytes."""
    chunks = []
    stream = sd.InputStream(samplerate=VOICE_SAMPLE_RATE, channels=1, dtype="int16",
                            callback=lambda data, frames, t, status: chunks.append(data.copy()))
    with stream:
        input("   Recording... press Enter when you have finished speaking.")
    audio = np.concatenate(chunks) if chunks else np.zeros((0, 1), dtype=np.int16)
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(VOICE_SAMPLE_RATE)
        w.writeframes(audio.tobytes())
    return buffer.getvalue()


def gemini_transcribe(client, types, wav: bytes) -> str:
    response = client.models.generate_content(
        model=GEMINI_MODEL,
        contents=[types.Content(role="user", parts=[
            types.Part.from_bytes(data=wav, mime_type="audio/wav"),
            types.Part.from_text(text="This is a spoken command for a drone. Write down exactly the words "
                                      "spoken, in the language spoken, and nothing else. If there is no "
                                      "clear speech, reply with exactly: [unclear]"),
        ])],
    )
    return (response.text or "").strip()


def whisper_transcribe(model, wav: bytes) -> str:
    """
    Whisper, limited to Chinese or English. Letting it guess among all languages made it pick
    Korean, Russian or Polish for some commands, and then retry again and again (up to 60 s
    for one command). Now it only chooses between zh and en, and does not retry.
    """
    with wave.open(io.BytesIO(wav)) as w:
        audio = np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16).astype(np.float32) / 32768
    _, _, all_probs = model.detect_language(audio)
    probs = dict(all_probs)
    language = "zh" if probs.get("zh", 0) > probs.get("en", 0) else "en"
    segments, _ = model.transcribe(audio, language=language, beam_size=1, temperature=0.0,
                                   initial_prompt=WHISPER_HINT[language], vad_filter=True,
                                   condition_on_previous_text=False, without_timestamps=True)
    return f"[{language}] " + " ".join(s.text.strip() for s in segments).strip()


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--reuse", action="store_true", help="use the recordings saved in result/stt/")
    args = parser.parse_args()
    os.makedirs(SAVE_DIR, exist_ok=True)

    if args.reuse:
        paths = sorted(glob.glob(os.path.join(SAVE_DIR, "*.wav")))
        if not paths:
            sys.exit(f"No recordings in {SAVE_DIR}. Run without --reuse first.")
        recordings = [(os.path.basename(p), open(p, "rb").read()) for p in paths]
    else:
        sd = load_sounddevice()
        if sd is None:
            sys.exit("Microphone not available (see the voice setup notes).")
        print("Say a drone command after pressing Enter; press Enter again when done.")
        print("Suggestions:", " | ".join(SUGGESTED))
        print("Type q and Enter to stop recording and start the comparison.\n")
        recordings = []
        while True:
            if input(f"[{len(recordings) + 1}] Press Enter to record (q = done): ").strip().lower() == "q":
                break
            wav = record_until_enter(sd)
            name = f"cmd_{len(recordings) + 1:02d}.wav"
            with open(os.path.join(SAVE_DIR, name), "wb") as f:
                f.write(wav)
            recordings.append((name, wav))
        if not recordings:
            return

    print("\nLoading Whisper models (the first time this downloads them)...")
    from faster_whisper import WhisperModel
    models = {}
    for size in WHISPER_SIZES:
        started = time.time()
        models[size] = WhisperModel(size, device="cpu", compute_type="int8")
        print(f"   whisper-{size} ready ({time.time() - started:.1f}s)")

    gemini = None
    if os.environ.get("GEMINI_API_KEY"):
        from google import genai
        from google.genai import types
        gemini = (genai.Client(), types)

    totals = {}
    for name, wav in recordings:
        seconds = (len(wav) - 44) / 2 / VOICE_SAMPLE_RATE
        print(f"\n=== {name} ({seconds:.1f}s of audio)")
        engines = ([("gemini", lambda w: gemini_transcribe(*gemini, w))] if gemini else []) + \
                  [(f"whisper-{s}", lambda w, m=models[s]: whisper_transcribe(m, w)) for s in WHISPER_SIZES]
        for engine, transcribe in engines:
            started = time.time()
            try:
                text = transcribe(wav)
            except Exception as e:
                text = f"ERROR: {e}"
            took = time.time() - started
            totals.setdefault(engine, []).append(took)
            print(f"   {engine:15} {took:5.2f}s  {text}")

    print("\nAverage time per command:")
    for engine, times in totals.items():
        print(f"   {engine:15} {sum(times) / len(times):5.2f}s")


if __name__ == "__main__":
    main()
