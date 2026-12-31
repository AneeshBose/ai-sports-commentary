"""Optional text-to-speech for the Sports Commentator project (CS05).

Each commentary line is synthesised with the open-source ``pyttsx3`` engine
(eSpeak NG on Linux, SAPI5 on Windows, NSSpeech on macOS). Speaking *rate* and
*volume* are scaled with the excitement level so that exciting moments sound
faster and louder. The individual clips are then merged into a single WAV whose
timeline follows the video time (silence is inserted between lines).
"""

import logging
import os
import tempfile
import wave
from typing import List, Optional, Tuple

log = logging.getLogger("commentator.speech")


def merge_wavs(segments: List[Tuple[float, str]], out_path: str) -> float:
    """Concatenate WAV clips, padding with silence so each starts at its time.

    Args:
        segments: ``[(start_time_s, wav_path), ...]`` sorted by start time. If a
            clip would start before the previous one has ended it is appended
            right after it (clips never overlap).
        out_path: Destination WAV file.

    Returns:
        Total duration of the merged audio in seconds.
    """
    params = None
    frames_written = 0
    out = None
    try:
        for start_s, path in segments:
            with wave.open(path, "rb") as src:
                if params is None:
                    params = src.getparams()
                    out = wave.open(out_path, "wb")
                    out.setparams(params)
                rate, width, ch = src.getframerate(), src.getsampwidth(), src.getnchannels()
                target = int(start_s * rate)
                if target > frames_written:  # pad with silence up to the target
                    out.writeframes(b"\x00" * (target - frames_written) * width * ch)
                    frames_written = target
                data = src.readframes(src.getnframes())
                out.writeframes(data)
                frames_written += src.getnframes()
        return frames_written / float(params.framerate) if params else 0.0
    finally:
        if out is not None:
            out.close()


class SpeechSynthesizer:
    """Turns commentary text into speech audio (optional feature)."""

    BASE_RATE = 165      # words per minute at excitement level 1
    RATE_STEP = 14       # extra words per minute per excitement level
    BASE_VOLUME = 0.7
    VOLUME_STEP = 0.075

    def __init__(self):
        """Initialise the pyttsx3 engine; ``available`` is False on failure."""
        self.available = False
        self.engine = None
        self._tmpdir = tempfile.mkdtemp(prefix="commentary_tts_")
        self._segments: List[Tuple[float, str]] = []
        try:
            import pyttsx3
            self.engine = pyttsx3.init()
            self.available = True
        except Exception as exc:  # package or system speech engine missing
            log.warning("TTS unavailable (%s: %s). On Linux install 'espeak-ng'.",
                        type(exc).__name__, exc)

    def add_line(self, time_s: float, text: str, excitement: int) -> Optional[str]:
        """Synthesise one line to a temp WAV and remember it for merging.

        Rate and volume grow with ``excitement`` (1..5) to mimic a commentator
        who gets louder and faster in exciting moments.
        """
        if not self.available:
            return None
        path = os.path.join(self._tmpdir, f"line_{len(self._segments):04d}.wav")
        try:
            self.engine.setProperty("rate", self.BASE_RATE + self.RATE_STEP * excitement)
            self.engine.setProperty("volume", min(1.0, self.BASE_VOLUME + self.VOLUME_STEP * excitement))
            self.engine.save_to_file(text, path)
            self.engine.runAndWait()
            if not os.path.exists(path) or os.path.getsize(path) < 100:
                raise RuntimeError("engine produced no audio")
            self._segments.append((time_s, path))
            return path
        except Exception as exc:
            log.warning("TTS failed for one line: %s", exc)
            return None

    def save(self, out_path: str) -> Optional[float]:
        """Merge all synthesised lines into ``out_path``; returns duration or None."""
        if not self._segments:
            return None
        try:
            return merge_wavs(sorted(self._segments), out_path)
        except (wave.Error, OSError, EOFError) as exc:
            log.warning("Could not write audio file %s: %s", out_path, exc)
            return None
