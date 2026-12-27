"""
Speech-to-text on this computer with faster-whisper, for Chinese and English drone commands.

Used by main.py (Ollama backend, SPEECH_TO_TEXT = "whisper") and utils/stt_benchmark.py.
The model files are downloaded once, on first use, to ~/.cache/huggingface/hub/.
"""
import io
import logging
import threading
import time
import wave
from typing import Optional, Tuple

import numpy as np

# faster-whisper logs two lines per recording ("Processing audio...", "VAD filter removed...").
logging.getLogger("faster_whisper").setLevel(logging.WARNING)

# Example sentences given to Whisper as a hint, one set per language: it then spells drone
# words (and units: 公分, not 公尺) the way these do.
WHISPER_HINT = {
    "en": ("Drone commands: take off, land, fly forward, back, left, right, up, down, turn right "
           "90 degrees, move back 20, go up 30 centimeters, fly to the lamp, what do you see."),
    "zh": "無人機指令：起飛，降落，往前飛五十公分，往後，往左，往右，上升三十公分，下降，右轉九十度，飛到檯燈，你看到什麼。",
}


def wav_to_float32(wav: bytes) -> np.ndarray:
    """16-bit mono WAV bytes -> float samples in [-1, 1], as Whisper expects."""
    with wave.open(io.BytesIO(wav)) as w:
        return np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16).astype(np.float32) / 32768


def transcribe(model, wav: bytes) -> Tuple[str, str]:
    """
    Return (text, language) for a recording; language is "zh" or "en", text is "" if nothing
    was heard.

    Whisper is limited to Chinese or English. Letting it guess among all languages made it pick
    Korean, Russian or Polish for some commands, and then retry again and again (up to 60 s for
    one command). Now it only chooses between zh and en, and does not retry (temperature 0).
    """
    audio = wav_to_float32(wav)
    _, _, all_probs = model.detect_language(audio)
    probs = dict(all_probs)
    language = "zh" if probs.get("zh", 0) > probs.get("en", 0) else "en"
    segments, _ = model.transcribe(audio, language=language, beam_size=1, temperature=0.0,
                                   initial_prompt=WHISPER_HINT[language], vad_filter=True,
                                   condition_on_previous_text=False, without_timestamps=True)
    return " ".join(s.text.strip() for s in segments).strip(), language


class WhisperTranscriber:
    """
    Loads a Whisper model in the background at startup (about 1 s, or a download the first
    time), so the program starts at once; the first voice command waits for it if needed.
    """

    def __init__(self, size: str = "small"):
        self.size = size
        self.model = None
        self.error: Optional[str] = None
        self._ready = threading.Event()
        threading.Thread(target=self._load, daemon=True).start()

    def _load(self):
        try:
            from faster_whisper import WhisperModel
            started = time.time()
            # No NVIDIA GPU on this computer: run on the CPU, with 8-bit weights for speed.
            self.model = WhisperModel(self.size, device="cpu", compute_type="int8")
            logging.info(f"Whisper '{self.size}' speech-to-text ready ({time.time() - started:.1f}s).")
        except Exception as e:
            self.error = str(e)
            logging.error(f"Could not load Whisper '{self.size}': {e}")
        finally:
            self._ready.set()

    def transcribe(self, wav: bytes, wait_s: float = 120) -> Tuple[str, str]:
        """(text, language) for a recording. Raises RuntimeError if the model is unavailable."""
        if not self._ready.wait(wait_s):
            raise RuntimeError("Whisper is still loading")
        if self.model is None:
            raise RuntimeError(f"Whisper is not available: {self.error}")
        return transcribe(self.model, wav)
