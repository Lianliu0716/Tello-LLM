"""
Simple push-to-talk voice recording helper for Gemini multimodal audio input.

Records 16 kHz mono 16-bit PCM audio in memory as WAV bytes so it can be sent
directly to Gemini without saving temporary files or running a local STT model.
"""
import io
import logging
import wave
from typing import Optional, Tuple

import numpy as np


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
    try:
        import sounddevice as sd
    except ImportError:
        logging.error(
            "Voice input requires 'sounddevice'. Install it with: "
            "pip install --no-cache-dir sounddevice"
        )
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

    if not chunks:
        print("   [Voice] Cancelled (no audio captured).", flush=True)
        return None, None

    audio = np.concatenate(chunks, axis=0)
    duration_s = len(audio) / float(sample_rate)
    if duration_s < min_duration_s:
        print(f"   [Voice] Ignored (too short: {duration_s:.2f}s).", flush=True)
        return None, None

    rms = float(np.sqrt(np.mean(audio.astype(np.float32) ** 2)))
    if rms < min_rms:
        print(
            f"   [Voice] Ignored (too quiet / silence, rms={rms:.1f}). Check mic input.",
            flush=True,
        )
        return None, None

    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)  # 16-bit PCM
        wf.setframerate(sample_rate)
        wf.writeframes(audio.tobytes())

    print(
        f"   [Voice] Captured {duration_s:.1f}s ({len(buf.getvalue()) // 1024} KB). Sending to Gemini...",
        flush=True,
    )
    return buf.getvalue(), None
