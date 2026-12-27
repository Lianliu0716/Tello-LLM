import io
import logging
import os
import queue
import threading
import time
from datetime import datetime
from typing import Callable, Optional

import numpy as np
from djitellopy import Tello
from PIL import Image

from config import SHOW_VIDEO_STREAM
from voice_input import HOLD_MAX_S, encode_wav, load_sounddevice

os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")

WINDOW_SIZE = (720, 540)  # initial size; the window can be resized
FPS = 30

# Directory where captured benchmark images are saved (relative to this file).
CAPTURE_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "result", "captures")


class VideoStreamer:
    """
    Shows the Tello video in a pygame window and handles keys pressed in that window.

    Window keys:
      hold the push-to-talk key (Space)  record a voice command; release to send it
      c                                  capture and save the current frame to result/captures/
      x                                  E-STOP
      l                                  land
      q or closing the window            quit the program

    Commands from the window go into `self.events` as ("text", str) or ("voice", wav_bytes);
    main.py reads them together with the terminal input.

    `self.frame` always holds the latest camera frame (RGB numpy array). To draw on the video
    (e.g. object-detection boxes), run the detector in its own thread on `self.frame` and put
    the annotated image in `self.display_frame`; the window shows that instead when it is set.
    """

    def __init__(self, tello_instance: Tello, voice_enabled: bool = False, sample_rate: int = 16000,
                 ptt_key: str = " ", on_emergency: Optional[Callable[[], None]] = None,
                 on_land: Optional[Callable[[], None]] = None):
        self.tello = tello_instance
        self.frame = None
        self.display_frame = None
        self.running = False
        self.events: "queue.Queue" = queue.Queue()
        self.video_thread = threading.Thread(target=self._video_loop, daemon=True)
        self.window_name = "Tello Vision System"
        self.voice_enabled = voice_enabled
        self.sample_rate = sample_rate
        self.ptt_key = ptt_key
        self.on_emergency = on_emergency
        self.on_land = on_land
        self._stream = None
        self._chunks = []
        self._rec_started = 0.0
        self._status = ""
        self._status_until = 0.0

    # --- Recording (hold-to-talk) ---
    def _start_recording(self):
        if not self.voice_enabled or self._stream is not None:
            return
        sd = load_sounddevice()
        if sd is None:
            self._show_status("Microphone unavailable")
            return
        self._chunks = []

        def _callback(indata, frames, time_info, status):
            self._chunks.append(indata.copy())

        try:
            self._stream = sd.InputStream(samplerate=self.sample_rate, channels=1, dtype="int16",
                                          callback=_callback)
            self._stream.start()
            self._rec_started = time.time()
        except Exception as e:
            self._stream = None
            logging.error(f"Could not record from microphone: {e}")
            self._show_status("Microphone error")

    def _stop_recording(self, send: bool = True):
        stream, self._stream = self._stream, None
        if stream is None:
            return
        try:
            stream.stop()
            stream.close()
        except Exception as e:
            logging.debug(f"Error closing microphone stream: {e}")
        if not send:
            self._show_status("Recording cancelled")
            return
        print()  # start the voice messages below the terminal prompt
        wav = encode_wav(self._chunks, self.sample_rate, min_duration_s=0.3, min_rms=30.0)
        if wav:
            self.events.put(("voice", wav))
            self._show_status("Voice sent")
        else:
            self._show_status("Too short or too quiet")

    def _show_status(self, text: str, seconds: float = 2.0):
        self._status = text
        self._status_until = time.time() + seconds

    # --- Image capture ---
    def capture_frame(self) -> str:
        """
        Save the current camera frame as a PNG file inside result/captures/.

        Returns the saved file path on success, or an error message string.
        The frame size is whatever the Tello camera provides (typically 960x720).
        The frame is an RGB numpy array; Pillow saves it at its native resolution.
        """
        frame = self.frame
        if frame is None:
            msg = "Capture failed: no frame available yet (video stream not ready)."
            logging.warning(msg)
            return msg
        try:
            os.makedirs(CAPTURE_DIR, exist_ok=True)
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            # Several captures can land in the same second (repeated key presses, or the key
            # and the capture_image tool together). Opening with "x" fails if the name is
            # already taken, so every capture gets its own file: tello_<time>.png, then
            # tello_<time>_2.png, tello_<time>_3.png, ...
            count = 1
            while True:
                suffix = "" if count == 1 else f"_{count}"
                filepath = os.path.join(CAPTURE_DIR, f"tello_{timestamp}{suffix}.png")
                try:
                    output = open(filepath, "xb")
                    break
                except FileExistsError:
                    count += 1
            # frame is an RGB numpy array from djitellopy; height x width x 3.
            # Pillow saves it at the array's native resolution — no hardcoded size needed.
            try:
                with output:
                    Image.fromarray(np.ascontiguousarray(frame)).save(output, format="PNG")
            except Exception:
                os.remove(filepath)  # do not leave an empty or partial image behind
                raise
            logging.info(f"Frame captured: {filepath}  (size: {frame.shape[1]}x{frame.shape[0]})")
            return filepath
        except Exception as e:
            msg = f"Capture failed: {e}"
            logging.error(msg)
            return msg

    def get_jpeg(self, max_width: int = 640) -> Optional[bytes]:
        """
        The current camera frame as JPEG bytes, shrunk to at most max_width pixels wide,
        to send to an LLM with a command. None when no frame has arrived yet.
        """
        frame = self.frame
        if frame is None:
            return None
        try:
            image = Image.fromarray(np.ascontiguousarray(frame))
            if image.width > max_width:
                image = image.resize((max_width, round(image.height * max_width / image.width)))
            buffer = io.BytesIO()
            image.save(buffer, format="JPEG", quality=85)
            return buffer.getvalue()
        except Exception as e:
            logging.warning(f"Could not prepare the camera frame for the LLM: {e}")
            return None

    # --- Window keys ---
    def _handle_event(self, pygame, ev):
        if ev.type == pygame.QUIT:
            self._quit()
        elif ev.type == pygame.KEYDOWN:
            if ev.key == ord(self.ptt_key):
                self._start_recording()
            elif ev.key == pygame.K_x:
                self._stop_recording(send=False)
                if self.on_emergency:
                    self.on_emergency()  # real drone: send E-STOP at once, even if a command is running
                self.events.put(("text", "x"))
                self._show_status("E-STOP")
            elif ev.key == pygame.K_l:
                self._stop_recording(send=False)
                if self.on_land:
                    self.on_land()  # real drone: stop and land at once, even if a command is running
                self.events.put(("text", "l"))
                self._show_status("Land")
            elif ev.key == pygame.K_c:
                filepath = self.capture_frame()
                if filepath.startswith("Capture failed"):
                    self._show_status(filepath)
                else:
                    self._show_status(f"Saved: {os.path.basename(filepath)}")
                    print(f"[Capture] {filepath}")
            elif ev.key == pygame.K_q:
                self._quit()
        elif ev.type == pygame.KEYUP and ev.key == ord(self.ptt_key):
            self._stop_recording()
        elif ev.type == pygame.WINDOWFOCUSLOST and self._stream is not None:
            # The key release would go to another window and never arrive here.
            self._stop_recording(send=False)

    def _quit(self):
        print("Video window closed, stopping program...")
        self.running = False
        self.events.put(("text", "quit"))

    # --- Drawing ---
    def _draw(self, pygame, screen, font):
        frame = self.display_frame if self.display_frame is not None else self.frame
        screen.fill((0, 0, 0))
        if frame is not None:
            frame = np.ascontiguousarray(frame)
            h, w = frame.shape[:2]
            surface = pygame.image.frombuffer(frame.tobytes(), (w, h), "RGB")
            screen.blit(pygame.transform.scale(surface, screen.get_size()), (0, 0))

        width, height = screen.get_size()
        if self._stream is not None:
            pygame.draw.circle(screen, (230, 30, 30), (28, 28), 12)
            label = font.render(f"REC {time.time() - self._rec_started:.1f}s", True, (255, 255, 255))
            screen.blit(label, (48, 17))
        elif self._status and time.time() < self._status_until:
            screen.blit(font.render(self._status, True, (255, 230, 80)), (16, 17))

        key_name = "Space" if self.ptt_key == " " else self.ptt_key
        hint = (f"Hold {key_name} = talk   c = capture   x = E-STOP   l = land   q = quit" if self.voice_enabled
                else "c = capture   x = E-STOP   l = land   q = quit")
        text = font.render(hint, True, (255, 255, 255))
        bar = pygame.Surface((width, text.get_height() + 10), pygame.SRCALPHA)
        bar.fill((0, 0, 0, 140))
        screen.blit(bar, (0, height - bar.get_height()))
        screen.blit(text, (10, height - bar.get_height() + 5))

    def _video_loop(self):
        pygame = None
        try:
            frame_reader = self.tello.get_frame_read()
            if not SHOW_VIDEO_STREAM:
                while self.running:
                    self.frame = frame_reader.frame
                    time.sleep(0.01)
                return

            import pygame
            pygame.display.init()
            pygame.font.init()
            screen = pygame.display.set_mode(WINDOW_SIZE, pygame.RESIZABLE)
            pygame.display.set_caption(self.window_name)
            font = pygame.font.SysFont(None, 26)
            clock = pygame.time.Clock()
            while self.running:
                for ev in pygame.event.get():
                    self._handle_event(pygame, ev)
                if self._stream is not None and time.time() - self._rec_started > HOLD_MAX_S:
                    self._stop_recording()  # safety cap, e.g. if a key release was missed
                self.frame = frame_reader.frame
                self._draw(pygame, screen, font)
                pygame.display.flip()
                clock.tick(FPS)
        except Exception as e:
            logging.error(f"Video stream thread error: {e}", exc_info=True)
        finally:
            self._stop_recording(send=False)
            if pygame is not None:
                pygame.quit()

    def start(self):
        """Start the video stream thread."""
        if not self.running:
            self.running = True
            self.video_thread.start()
            logging.info("Video stream thread started.")

    def stop(self):
        """Stop the video stream thread."""
        if self.running:
            self.running = False
            self.video_thread.join(timeout=2)
            logging.info("Video stream thread stopped.")
