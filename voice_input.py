"""
Simple push-to-talk voice recording helper for Gemini multimodal audio input.

Records 16 kHz mono 16-bit PCM audio in memory as WAV bytes so it can be sent
directly to Gemini without saving temporary files or running a local STT model.
"""
import io
import logging
import wave
from typing import Optional

import numpy as np


def record_voice_wav(
    sample_rate: int = 16000,
    min_duration_s: float = 0.3,
    min_rms: float = 80.0,
) -> Optional[bytes]:
    """
    Record from the default microphone until the user presses Enter.

    Returns WAV-encoded audio bytes, or None if sounddevice is unavailable,
    the recording is too short/silent, or recording fails.
    """
    try:
        import sounddevice as sd
    except ImportError:
        logging.error(
            "Voice input requires 'sounddevice'. Install it with: "
            "pip install --no-cache-dir sounddevice"
        )
        return None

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
            input("   [REC] Speaking... press [Enter] to stop: ")
    except Exception as e:
        logging.error(
            f"Could not record from microphone: {e}. "
            "On macOS, ensure your terminal app has Microphone permission in System Settings."
        )
        return None

    if not chunks:
        logging.info("Voice input cancelled (no audio captured).")
        return None

    audio = np.concatenate(chunks, axis=0)
    duration_s = len(audio) / float(sample_rate)
    if duration_s < min_duration_s:
        logging.info(f"Voice input ignored (too short: {duration_s:.2f}s).")
        return None

    rms = float(np.sqrt(np.mean(audio.astype(np.float32) ** 2)))
    if rms < min_rms:
        logging.info(
            f"Voice input ignored (too quiet / silence, rms={rms:.1f}). "
            "Check microphone input level and try again."
        )
        return None

    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)  # 16-bit PCM
        wf.setframerate(sample_rate)
        wf.writeframes(audio.tobytes())

    logging.info(f"Captured {duration_s:.1f}s of audio ({len(buf.getvalue()) // 1024} KB). Sending to Gemini...")
    return buf.getvalue()
