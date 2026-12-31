#!/usr/bin/env python3
"""Web dashboard for Sports Commentator from Video (Capstone_Project-CS[05]).

Start it with ``python main.py --ui`` (or ``python -m commentator.web.dashboard``) and open
http://localhost:8000. A zero-dependency HTTP server (Python stdlib
``ThreadingHTTPServer``) wraps the pipeline modules (``video_analyzer``,
``llm_clients``, ``commentary``, ``speech``) with:

* Video file upload, local path, RTSP/HTTP stream URL, or webcam input.
* Live vs. Post-Game Highlights mode.
* Commentary streamed to the page **token by token** (Server-Sent Events).
* **Playback-synchronised commentary** for video files: the page reports every
  play / pause / seek / buffering event of its ``<video>`` element
  (``POST /api/playback/<job>``) and commentary is generated only while the
  video plays. Pausing or seeking cancels the line being generated at once (see
  ``PlaybackClock`` and ``DashboardController._run_synced``). Webcams and stream
  URLs cannot be paused, so for them commentary follows the incoming frames.
* Optional TTS audio per line (Piper -> espeak-ng -> pyttsx3) played in sync.
* Interactive user feedback/correction persisted to ``feedback.jsonl`` and
  immediately applied to subsequent lines (plus on-demand line regeneration).
"""

import argparse
import base64
import json
import logging
import math
import mimetypes
import os
import queue
import re
import shutil
import socket
import subprocess
import tempfile
import threading
import time
import uuid
import wave
from dataclasses import dataclass, field
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Dict, List, Optional, Set, Tuple
from urllib.parse import unquote, urlparse

import numpy as np
import requests

from commentator.commentary import CommentaryEngine, CommentaryLine, FeedbackStore, format_clock
from commentator.evaluation import mean
from commentator.llm_clients import CommentatorLLM, OllamaClient, SceneAnalyst, normalize_host
from commentator.speech import SpeechSynthesizer, merge_wavs
from commentator.video_analyzer import (ActionRecognizer, KeyMoment, LiveGate, PlaybackReader,
                            VideoAnalyzer)

log = logging.getLogger("commentator.dashboard")

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
UI_HTML_PATH = os.path.join(BASE_DIR, "dashboard_ui.html")
PIPER_DIR = os.path.expanduser("~/.local/piper")
MAX_JSON_BYTES = 1_000_000     # largest accepted JSON request body
FIRST_WINDOW_S = 1.5           # opening live window pre-generated for instant 0:00 start
HIGHLIGHT_LEAD_S = 1.5         # start a highlight's commentary this long before its peak

# Backend-tunable pipeline defaults (kept out of the browser UI for simplicity).
DEFAULT_TUNING: Dict[str, Any] = {
    "max_highlights": 6,
    "min_gap": 8.0,
    "clip_seconds": 6.0,
    "window": 6.0,
    "live_threshold": 1.2,
    "realtime": False,
    "max_seconds": None,
}


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #
def find_piper() -> Tuple[Optional[str], List[Dict[str, str]]]:
    """Locate the Piper neural TTS binary and available ``.onnx`` voice models."""
    binary = shutil.which("piper")
    local_bin = os.path.join(PIPER_DIR, "piper")
    if not binary and os.path.isfile(local_bin) and os.access(local_bin, os.X_OK):
        binary = local_bin

    voices: List[Dict[str, str]] = []
    voice_dir = os.path.join(PIPER_DIR, "voices")
    if binary and os.path.isdir(voice_dir):
        preferred_order = [
            "en_US-ryan-high",
            "en_GB-cori-high",
            "en_GB-alan-medium",
            "en_US-ryan-medium",
        ]
        labels = {
            "en_US-ryan-high": "Ryan (US Broadcaster — Studio High)",
            "en_GB-cori-high": "Cori (British Broadcaster — Studio High)",
            "en_GB-alan-medium": "Alan (British Broadcaster — Fast)",
            "en_US-ryan-medium": "Ryan (US Broadcaster — Fast)",
        }
        found = [f[:-5] for f in sorted(os.listdir(voice_dir)) if f.endswith(".onnx")]
        ordered = [v for v in preferred_order if v in found] + [
            v for v in found if v not in preferred_order
        ]
        for vid in ordered:
            voices.append({
                "id": vid,
                "label": labels.get(vid, f"{vid} (Neural)"),
                "path": os.path.join(voice_dir, f"{vid}.onnx"),
            })
    return binary, voices


def apply_broadcast_dynamics(wav_path: str, excitement: int) -> None:
    """Apply subtle broadcast mic presence and excitement-scaled loudness to a WAV."""
    try:
        with wave.open(wav_path, "rb") as wf:
            params = wf.getparams()
            if params.sampwidth != 2:
                return
            raw = wf.readframes(params.nframes)
        samples = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
        if samples.size < 16:
            return
        # Gentle high-frequency presence lift so the voice cuts through cleanly
        pre = np.empty_like(samples)
        pre[0] = samples[0]
        pre[1:] = samples[1:] - 0.18 * samples[:-1]
        samples = 0.78 * samples + 0.22 * pre
        peak = float(np.max(np.abs(samples)))
        if peak < 1e-4:
            return
        # Scale energy with excitement: warm at 1, punchy & loud at 5
        drive = 1.05 + 0.12 * (excitement - 1)
        target_peak = min(0.96, 0.78 + 0.045 * (excitement - 1))
        samples = np.tanh((samples / peak) * drive)
        samples = samples / max(float(np.max(np.abs(samples))), 1e-4) * target_peak
        out_int16 = np.clip(samples * 32767.0, -32768, 32767).astype(np.int16)
        with wave.open(wav_path, "wb") as wf:
            wf.setparams(params)
            wf.writeframes(out_int16.tobytes())
    except Exception as exc:
        log.debug("Broadcast dynamics skipped: %s", exc)


def wav_duration(path: str) -> float:
    """Return the duration of a WAV file in seconds (0.0 on error)."""
    try:
        with wave.open(path, "rb") as wf:
            rate = wf.getframerate()
            return wf.getnframes() / float(rate) if rate else 0.0
    except Exception:
        return 0.0


def is_playable_file(source: str) -> bool:
    """Return True if ``source`` is an existing local file browsers can stream."""
    return (
        bool(source)
        and not str(source).isdigit()
        and "://" not in str(source)
        and os.path.isfile(source)
    )


def reading_seconds(text: str) -> float:
    """How long a text cue stays on screen without audio (~2.5 words/s, min 4.5 s)."""
    return max(4.5, len(text.split()) / 2.5)


def serialize_line(index: int, line: CommentaryLine, moment: KeyMoment,
                   audio_url: Optional[str] = None,
                   audio_duration_s: float = 0.0,
                   cue_start_s: Optional[float] = None,
                   cue_end_s: Optional[float] = None,
                   original_text: Optional[str] = None,
                   corrected: bool = False) -> Dict[str, Any]:
    """Convert a ``CommentaryLine`` + ``KeyMoment`` to a JSON-serializable dict.

    ``cue_start_s`` / ``cue_end_s`` are the video times during which the page
    shows the line over the video and plays its audio.
    """
    keyframe_b64 = ""
    if moment.keyframes_jpeg:
        mid = len(moment.keyframes_jpeg) // 2
        keyframe_b64 = base64.b64encode(moment.keyframes_jpeg[mid]).decode("ascii")
    c_start = moment.start_s if cue_start_s is None else cue_start_s
    c_end = (
        c_start + audio_duration_s
        if (cue_end_s is None and audio_duration_s > 0)
        else (max(moment.end_s, c_start + 4.5) if cue_end_s is None else cue_end_s)
    )
    return {
        "index": index,
        "time_s": round(line.time_s, 2),
        "start_s": round(moment.start_s, 2),
        "end_s": round(moment.end_s, 2),
        "cue_start_s": round(c_start, 2),
        "cue_end_s": round(c_end, 2),
        "audio_duration_s": round(audio_duration_s, 2),
        "clock": line.clock,
        "text": line.text,
        "original_text": original_text if original_text is not None else line.text,
        "corrected": corrected,
        "interrupted": line.interrupted,
        "excitement": line.excitement,
        "actions": [[a, round(p, 3)] for a, p in line.actions],
        "scene": line.scene,
        "surface": moment.surface,
        "keyframe_b64": keyframe_b64,
        "latency_s": round(line.latency_s, 2),
        "first_token_s": round(line.first_token_s, 3) if line.first_token_s else None,
        "source": line.source,
        "audio_url": audio_url,
    }


def synthesize_single_wav(text: str, excitement: int, out_path: str,
                          voice_id: Optional[str] = None,
                          max_duration_s: Optional[float] = None) -> float:
    """Synthesise one commentary line into ``out_path`` and return its duration.

    Prefers Piper neural TTS (natural broadcaster voice with subtle excitement
    cadence scaling), falling back to ``espeak-ng`` and ``SpeechSynthesizer``.
    If ``max_duration_s`` is given and Piper's output exceeds it, re-synthesises
    once at a brisker cadence (clamped to natural limits) so the voiceover stays
    within its video slot. Returns ``0.0`` if synthesis fails.
    """
    piper_bin, voices = find_piper()
    if piper_bin and voices:
        selected = next((v for v in voices if v["id"] == voice_id), voices[0])
        # Expressive broadcast prosody scaled by excitement (1 = calm, 5 = electric):
        # faster cadence, higher pitch/prosody variance, tighter sentence pauses.
        exc = max(1, min(5, int(excitement)))
        length_scale = max(0.78, 0.98 - 0.045 * (exc - 1))
        noise_scale = min(0.95, 0.62 + 0.08 * (exc - 1))
        noise_w = min(1.00, 0.76 + 0.06 * (exc - 1))
        sent_silence = max(0.05, 0.16 - 0.025 * (exc - 1))
        espeak_data = os.path.join(PIPER_DIR, "espeak-ng-data")

        def run_piper(scale: float) -> float:
            """Invoke the Piper binary at the given speaking speed and return WAV duration."""
            cmd = [
                piper_bin,
                "--model", selected["path"],
                "--length_scale", f"{scale:.2f}",
                "--noise_scale", f"{noise_scale:.2f}",
                "--noise_w", f"{noise_w:.2f}",
                "--sentence_silence", f"{sent_silence:.2f}",
                "--output_file", out_path,
            ]
            if os.path.isdir(espeak_data):
                cmd.extend(["--espeak_data", espeak_data])
            subprocess.run(
                cmd,
                input=text.encode("utf-8"),
                check=True,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                timeout=30,
            )
            return wav_duration(out_path)

        try:
            dur = run_piper(length_scale)
            if max_duration_s and dur > max_duration_s and dur > 0.5:
                tighter = max(0.68, length_scale * (max_duration_s / dur) * 0.96)
                if tighter < length_scale - 0.03:
                    dur = run_piper(tighter)
            if dur > 0.05:
                apply_broadcast_dynamics(out_path, exc)
                return dur
        except Exception as exc:
            log.warning("Piper neural TTS failed, falling back: %s", exc)

    rate = SpeechSynthesizer.BASE_RATE + SpeechSynthesizer.RATE_STEP * excitement
    espeak = shutil.which("espeak-ng") or shutil.which("espeak")
    if espeak:
        amp = min(200, int(100 + 20 * excitement))
        try:
            subprocess.run(
                [espeak, "-w", out_path, "-s", str(rate), "-a", str(amp), "--", text],
                check=True,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                timeout=30,
            )
            dur = wav_duration(out_path)
            if dur > 0.05:
                return dur
        except Exception as exc:
            log.warning("espeak-ng synthesis failed: %s", exc)

    tts = SpeechSynthesizer()
    if not tts.available:
        return 0.0
    wav = tts.add_line(0.0, text, excitement)
    if not wav or not os.path.isfile(wav):
        return 0.0
    shutil.copyfile(wav, out_path)
    return wav_duration(out_path)


# --------------------------------------------------------------------------- #
# Playback clock (browser <video> element -> server)
# --------------------------------------------------------------------------- #
class PlaybackClock:
    """Thread-safe copy of the browser's playback position for one job.

    Between reports from the page the position is extrapolated with the wall
    clock and the playback rate. Every change that invalidates running work
    (play, pause, seek, buffering, stop) increments ``epoch`` and sets all cancel
    events handed out for the previous epoch, which stops the LLM stream at once.
    """

    JUMP_S = 1.0  # a reported position this far from the extrapolation is a seek

    def __init__(self):
        """Start paused at 0 s."""
        self._cond = threading.Condition()
        self._pos = 0.0
        self._wall = time.monotonic()
        self.rate = 1.0
        self.playing = False
        self.epoch = 0
        self._cancels: List[threading.Event] = []

    def _position(self) -> float:
        """Current position (caller must hold the lock)."""
        if self.playing:
            return self._pos + (time.monotonic() - self._wall) * self.rate
        return self._pos

    def position(self) -> float:
        """Current playback position in seconds of video time."""
        with self._cond:
            return self._position()

    def update(self, t: float, paused: bool, rate: float = 1.0, force: bool = False) -> bool:
        """Apply a report from the page; returns True if running work was cancelled.

        Args:
            t: ``video.currentTime`` reported by the browser.
            paused: True if the video is paused, ended or buffering.
            rate: ``video.playbackRate``.
            force: Treat the report as a discontinuity (explicit seek events).
        """
        with self._cond:
            jumped = self.playing and not paused and abs(t - self._position()) > self.JUMP_S
            changed = force or jumped or (self.playing == paused)  # play <-> pause
            self._pos, self._wall = max(0.0, t), time.monotonic()
            self.rate = min(max(rate, 0.1), 4.0)
            self.playing = not paused
            if changed:
                self._bump_locked()
            else:
                self._cond.notify_all()
            return changed

    def bump(self) -> None:
        """Invalidate running work without changing the position (stop / fallback)."""
        with self._cond:
            self._bump_locked()

    def _bump_locked(self) -> None:
        """Start a new epoch and cancel everything from the old one."""
        self.epoch += 1
        for ev in self._cancels:
            ev.set()
        self._cancels.clear()
        self._cond.notify_all()

    def cancel_token(self, epoch: int) -> threading.Event:
        """Return an event that becomes set as soon as ``epoch`` is over."""
        ev = threading.Event()
        with self._cond:
            if epoch != self.epoch:
                ev.set()
            else:
                self._cancels.append(ev)
        return ev

    def wait_until(self, t: float, epoch: int) -> bool:
        """Block until playback reaches ``t``; False if the epoch ended first."""
        with self._cond:
            while self.epoch == epoch:
                if self.playing:
                    remaining = (t - self._position()) / self.rate
                    if remaining <= 0:
                        return True
                    self._cond.wait(min(remaining, 0.25))
                else:
                    self._cond.wait(0.5)
            return False

    def wait_for_play(self, stop: threading.Event) -> int:
        """Block until the video plays (or ``stop`` is set); returns the epoch."""
        with self._cond:
            while not self.playing and not stop.is_set():
                self._cond.wait(0.5)
            return self.epoch

    def wait_epoch_change(self, epoch: int, stop: threading.Event) -> None:
        """Block until something happens in the player (or ``stop`` is set)."""
        with self._cond:
            while self.epoch == epoch and not stop.is_set():
                self._cond.wait(0.5)


# --------------------------------------------------------------------------- #
# Job state
# --------------------------------------------------------------------------- #
@dataclass
class CommentaryJob:
    """Tracks one highlights or live commentary run and its SSE subscribers.

    ``synced`` jobs (local video files) follow the page's playback clock;
    ``halt`` is set to leave the synchronised loop (Stop, or the browser cannot
    play the file, in which case ``unplayable`` is also set and the job falls
    back to generating commentary as fast as the frames are read).
    """

    job_id: str
    mode: str
    video_source: str
    config: Dict[str, Any]
    audio_dir: str
    status: str = "starting"
    phase: str = "loading_models"
    ready_to_play: bool = False
    progress: Optional[Dict[str, int]] = None
    status_message: str = "Initializing pipeline..."
    error: str = ""
    video_duration: float = 0.0
    video_playable: bool = False
    synced: bool = False
    lines: List[Dict[str, Any]] = field(default_factory=list)
    moments: List[KeyMoment] = field(default_factory=list)
    audio_segments: Dict[int, Tuple[float, str]] = field(default_factory=dict)
    merged_audio_path: Optional[str] = None
    merged_audio_url: Optional[str] = None
    engine: Optional[CommentaryEngine] = None
    clock: PlaybackClock = field(default_factory=PlaybackClock)
    stop_event: threading.Event = field(default_factory=threading.Event)
    halt: threading.Event = field(default_factory=threading.Event)
    unplayable: threading.Event = field(default_factory=threading.Event)
    lock: threading.Lock = field(default_factory=threading.Lock)
    subscribers: List[queue.Queue] = field(default_factory=list)

    def metrics(self) -> Dict[str, Any]:
        """Return summary latency and count metrics for this job."""
        t = self.engine.timings if self.engine else {}
        latencies = [l["latency_s"] for l in self.lines]

        def avg(key: str) -> float:
            """Mean of one engine timing list, rounded (0.0 if empty)."""
            values = t.get(key) or []
            return round(mean(values), 3 if key == "first_token" else 2) if values else 0.0

        return {
            "lines": len(self.lines),
            "template_fallbacks": sum(1 for l in self.lines if l["source"] == "template"),
            "interrupted": sum(1 for l in self.lines if l.get("interrupted")),
            "mean_latency_s": round(mean(latencies), 2) if latencies else 0.0,
            "mean_vision_s": avg("vision_llm"),
            "mean_text_s": avg("text_llm"),
            "mean_action_s": avg("action"),
            "mean_first_token_s": avg("first_token"),
        }

    def snapshot(self) -> Dict[str, Any]:
        """Return a JSON-serializable snapshot of the job."""
        with self.lock:
            return {
                "job_id": self.job_id,
                "mode": self.mode,
                "status": self.status,
                "phase": self.phase,
                "ready_to_play": self.ready_to_play,
                "progress": self.progress,
                "status_message": self.status_message,
                "error": self.error,
                "video_source": self.video_source,
                "video_playable": self.video_playable,
                "synced": self.synced,
                "video_url": f"/api/video/{self.job_id}" if self.video_playable else None,
                "video_duration": round(self.video_duration, 2),
                "merged_audio_url": self.merged_audio_url,
                "lines": list(self.lines),
                "metrics": self.metrics(),
            }

    def publish(self, event: str, data: Dict[str, Any]) -> None:
        """Push an SSE event to all connected listeners."""
        payload = (event, data)
        with self.lock:
            for q in list(self.subscribers):
                try:
                    q.put_nowait(payload)
                except queue.Full:
                    pass

    def set_status(self, message: str, status: Optional[str] = None,
                   phase: Optional[str] = None,
                   ready_to_play: Optional[bool] = None,
                   progress: Optional[Dict[str, int]] = None) -> None:
        """Update backend status/phase/readiness and push an SSE status event."""
        if status:
            self.status = status
        if phase is not None:
            self.phase = phase
        if ready_to_play is not None:
            self.ready_to_play = ready_to_play
        if progress is not None:
            self.progress = progress
        elif phase in ("ready", "watching", "done", "stopped", "error"):
            self.progress = None
        self.status_message = message
        self.publish("status", {
            "status": self.status,
            "phase": self.phase,
            "ready_to_play": self.ready_to_play,
            "progress": self.progress,
            "message": message,
        })

    def subscribe(self) -> queue.Queue:
        """Register an SSE listener; returns the queue its events arrive on."""
        q: queue.Queue = queue.Queue(maxsize=2000)  # token events are small but many
        with self.lock:
            self.subscribers.append(q)
        return q

    def unsubscribe(self, q: queue.Queue) -> None:
        """Remove a disconnected SSE listener."""
        with self.lock:
            if q in self.subscribers:
                self.subscribers.remove(q)

    def rebuild_merged_audio(self) -> Optional[str]:
        """Re-merge all per-line WAVs into a single synchronized WAV (clamped to video duration)."""
        with self.lock:
            segs = sorted(self.audio_segments.values(), key=lambda x: x[0])
            max_dur = self.video_duration if self.video_duration > 0 else 0.0
        if not segs:
            return None
        out_path = os.path.join(self.audio_dir, "merged.wav")
        try:
            merge_wavs(segs, out_path)
            if max_dur > 0:
                with wave.open(out_path, "rb") as wf:
                    params = wf.getparams()
                    max_frames = int(round(max_dur * params.framerate))
                    if params.nframes > max_frames > 0:
                        raw = wf.readframes(max_frames)
                        if params.sampwidth == 2:
                            samples = np.frombuffer(raw, dtype=np.int16).astype(np.float32)
                            fade = min(int(0.05 * params.framerate) * params.nchannels, samples.size)
                            if fade > 0:
                                samples[-fade:] *= np.linspace(1.0, 0.0, fade, dtype=np.float32)
                            raw = samples.astype(np.int16).tobytes()
                        with wave.open(out_path, "wb") as out_wf:
                            out_wf.setparams(params)
                            out_wf.writeframes(raw)
            with self.lock:
                self.merged_audio_path = out_path
                self.merged_audio_url = f"/api/audio/{self.job_id}/merged.wav?v={int(time.time() * 1000)}"
            return self.merged_audio_url
        except Exception as exc:
            log.warning("Failed to merge audio for job %s: %s", self.job_id, exc)
            return None


# --------------------------------------------------------------------------- #
# Application controller
# --------------------------------------------------------------------------- #
class DashboardController:
    """Manages jobs, uploaded files, cached TimeSformer, and user feedback."""

    def __init__(self, feedback_path: str = "feedback.jsonl",
                 ollama_host: Optional[str] = None,
                 tuning: Optional[Dict[str, Any]] = None):
        """Create the controller (temporary folders hold uploads and TTS audio)."""
        self.feedback_path = os.path.abspath(feedback_path)
        self.ollama_host = normalize_host(ollama_host)
        self.defaults: Dict[str, Any] = {**DEFAULT_TUNING, **(tuning or {})}
        self.feedback = FeedbackStore(self.feedback_path)
        self.feedback_lock = threading.Lock()
        self.upload_dir = tempfile.mkdtemp(prefix="commentator_uploads_")
        self.audio_root = tempfile.mkdtemp(prefix="commentator_audio_")
        self.jobs: Dict[str, CommentaryJob] = {}
        self.active_job_id: Optional[str] = None
        self._jobs_lock = threading.Lock()
        self._recognizer: Optional[ActionRecognizer] = None
        self._recognizer_lock = threading.Lock()
        self._tts_lock = threading.Lock()
        self.models_ready = False
        self.warmup_status = "warming"
        threading.Thread(target=self._prewarm_models, daemon=True).start()

    def _prewarm_models(self) -> None:
        """Load TimeSformer and warm default Ollama models in the background on boot."""
        try:
            self._get_recognizer()
            for model in ("gemma3:12b", "llama3.1:8b"):
                c = OllamaClient(model, self.ollama_host)
                if c.is_ready():
                    c.warm_up()
            self.models_ready = True
            self.warmup_status = "ready"
            log.info("Startup model pre-warm complete (TimeSformer + Ollama ready).")
        except Exception as exc:
            self.warmup_status = "idle"
            log.debug("Startup pre-warm skipped: %s", exc)

    # ---- Health & environment ------------------------------------------- #
    def health(self) -> Dict[str, Any]:
        """Check Ollama, pulled models, CUDA/TimeSformer, and TTS availability."""
        ollama_ok = False
        models: List[str] = []
        try:
            s = requests.Session()
            if re.match(r"^https?://(localhost|127\.0\.0\.1)", self.ollama_host):
                s.trust_env = False
            r = s.get(f"{self.ollama_host}/api/tags", timeout=3)
            if r.ok:
                ollama_ok = True
                models = [m.get("name", "") for m in r.json().get("models", [])]
        except requests.RequestException:
            pass

        cuda_name = None
        try:
            import torch
            if torch.cuda.is_available():
                cuda_name = torch.cuda.get_device_name(0)
        except Exception:
            pass

        piper_bin, piper_voices = find_piper()
        tts_engine = "piper" if (piper_bin and piper_voices) else None
        tts_ok = tts_engine is not None
        if not tts_ok and (shutil.which("espeak-ng") or shutil.which("espeak")):
            tts_ok = True
            tts_engine = "espeak-ng"
        if not tts_ok:
            try:
                import pyttsx3  # noqa: F401
                tts_ok = True
                tts_engine = "pyttsx3"
            except Exception:
                tts_ok = False

        with self.feedback_lock:
            fb_count = len(self.feedback.items)

        return {
            "ollama_host": self.ollama_host,
            "ollama_ok": ollama_ok,
            "models": models,
            "models_ready": self.models_ready,
            "warmup_status": self.warmup_status,
            "cuda_device": cuda_name,
            "tts_available": tts_ok,
            "tts_engine": tts_engine,
            "tts_voices": [{"id": v["id"], "label": v["label"]} for v in piper_voices],
            "feedback_count": fb_count,
            "feedback_file": self.feedback_path,
            "active_job_id": self.active_job_id,
        }

    # ---- TimeSformer lazy singleton ------------------------------------- #
    def _get_recognizer(self) -> Optional[ActionRecognizer]:
        """Load TimeSformer once and share it between jobs."""
        with self._recognizer_lock:
            if self._recognizer is None:
                self._recognizer = ActionRecognizer(ActionRecognizer.DEFAULT_MODEL)
            return self._recognizer

    # ---- File uploads --------------------------------------------------- #
    def save_upload(self, filename: str, data: bytes) -> Dict[str, Any]:
        """Store an uploaded video under a sanitised, unique name."""
        safe_name = re.sub(r"[^A-Za-z0-9._-]", "_", os.path.basename(filename or "video.mp4"))
        unique_name = f"{uuid.uuid4().hex[:8]}_{safe_name}"
        dest = os.path.join(self.upload_dir, unique_name)
        with open(dest, "wb") as fh:
            fh.write(data)
        return {"path": dest, "filename": safe_name, "size": len(data)}

    # ---- Jobs ----------------------------------------------------------- #
    def get_job(self, job_id: str) -> Optional[CommentaryJob]:
        """Return a job by id (or None)."""
        with self._jobs_lock:
            return self.jobs.get(job_id)

    def stop_active(self) -> bool:
        """Stop the running job; the line being generated is cancelled at once."""
        with self._jobs_lock:
            job = self.jobs.get(self.active_job_id) if self.active_job_id else None
        if job and job.status in ("starting", "scanning", "running"):
            job.stop_event.set()
            job.halt.set()
            job.clock.bump()
            return True
        return False

    def start_job(self, config: Dict[str, Any]) -> CommentaryJob:
        """Validate the request, create a job and start its worker thread."""
        self.stop_active()
        video_source = str(config.get("video_source", "")).strip()
        if not video_source:
            raise ValueError("Please provide a video file, stream URL, or webcam index.")
        if not video_source.isdigit() and "://" not in video_source and not os.path.exists(video_source):
            raise ValueError(f"Video file not found: {video_source}")

        mode = config.get("mode", "highlights")
        if mode not in ("highlights", "live"):
            raise ValueError(f"Invalid mode: {mode}")

        job_id = uuid.uuid4().hex[:10]
        audio_dir = os.path.join(self.audio_root, job_id)
        os.makedirs(audio_dir, exist_ok=True)
        playable = is_playable_file(video_source)
        merged_cfg = {**self.defaults, **{k: v for k, v in config.items() if v is not None}}
        job = CommentaryJob(
            job_id=job_id,
            mode=mode,
            video_source=video_source,
            config=merged_cfg,
            audio_dir=audio_dir,
            video_playable=playable,
            synced=playable,
        )
        with self._jobs_lock:
            self.jobs[job_id] = job
            self.active_job_id = job_id

        thread = threading.Thread(target=self._run_job, args=(job,), daemon=True)
        thread.start()
        return job

    def playback(self, job_id: str, msg: Dict[str, Any]) -> bool:
        """Apply a playback report from the page's ``<video>`` element.

        Events: ``play``/``playing``, ``pause``, ``seeking``/``seeked``,
        ``waiting`` (buffering), ``ended``, ``ratechange``, ``tick`` (1 s drift
        correction) and ``unplayable`` (the browser cannot decode the file).
        """
        job = self.get_job(job_id)
        if not job or not job.synced:
            return False
        event = str(msg.get("event", ""))[:20]
        if event == "unplayable":
            log.warning("Browser cannot play %s - generating without playback sync.",
                        job.video_source)
            job.unplayable.set()
            job.halt.set()
            job.clock.bump()
            return True
        try:
            t = float(msg.get("time", 0.0))
            rate = float(msg.get("rate", 1.0))
        except (TypeError, ValueError):
            return False
        if not (math.isfinite(t) and math.isfinite(rate)):
            return False
        paused = bool(msg.get("paused", True))
        if not job.ready_to_play and not paused:
            # Ignore premature play reports while backend is still preparing.
            return True
        changed = job.clock.update(t, paused, rate,
                                   force=event in ("seeking", "seeked"))
        if changed and job.status == "running" and job.mode == "live":
            if not paused:
                job.set_status("Playing — live commentary active.", phase="watching")
            elif event == "waiting":
                job.set_status("Buffering — live commentary paused.", phase="paused")
            elif event == "ended":
                job.set_status(f"Video ended ({len(job.lines)} lines).", phase="ready")
            else:
                job.set_status("Paused — press Play to resume live commentary.", phase="paused")
        if event == "ended" and job.config.get("tts", True) and job.audio_segments:
            threading.Thread(target=self._publish_merged_audio, args=(job,), daemon=True).start()
        return True

    def _publish_merged_audio(self, job: CommentaryJob) -> None:
        """Merge the per-line WAVs and offer the result to the page."""
        url = job.rebuild_merged_audio()
        if url:
            job.publish("line_updated", {"merged_audio_url": url})

    def _build_llms(self, cfg: Dict[str, Any]):
        """Create both LLM wrappers and load ready models into memory in the background."""
        host = cfg.get("ollama_host") or self.ollama_host
        v_model = cfg.get("vision_model") or "gemma3:12b"
        t_model = cfg.get("text_model") or "llama3.1:8b"
        vision = OllamaClient(v_model, host, temperature=0.2)
        text = OllamaClient(t_model, host, temperature=0.35)
        analyst = commentator = None
        if vision.is_ready():
            analyst = SceneAnalyst(vision)
            threading.Thread(target=vision.warm_up, daemon=True).start()
        if text.is_ready():
            commentator = CommentatorLLM(text)
            threading.Thread(target=text.warm_up, daemon=True).start()
        return analyst, commentator

    # ---- Job worker ------------------------------------------------------ #
    def _run_job(self, job: CommentaryJob) -> None:
        """Worker thread: build the pipeline, then run the synced or unsynced flow."""
        cfg = job.config
        try:
            job.set_status(
                "Loading models and connecting to Ollama...",
                status="scanning",
                phase="loading_models",
                ready_to_play=False,
            )
            recognizer = self._get_recognizer() if bool(cfg.get("use_action", True)) else None
            analyst, commentator = self._build_llms(cfg)
            job.engine = CommentaryEngine(analyst, commentator, cfg.get("sport", ""),
                                          self.feedback, job.mode, recognizer, max_sentences=2)
            analyzer = VideoAnalyzer(clip_seconds=float(cfg.get("clip_seconds") or 6.0))

            if job.synced:
                self._run_synced(job, analyzer)
            if job.unplayable.is_set() and not job.stop_event.is_set():
                job.synced = False
                job.set_status("Browser cannot play this file - generating commentary "
                               "without playback sync...", phase="running", ready_to_play=True)
            if not job.synced and not job.stop_event.is_set():
                self._run_unsynced(job, analyzer)

            merged_url = job.rebuild_merged_audio() if cfg.get("tts", True) else None
            job.status = "stopped" if job.stop_event.is_set() else "done"
            job.phase = "stopped" if job.status == "stopped" else "done"
            job.ready_to_play = True
            job.progress = None
            job.status_message = (
                f"Stopped ({len(job.lines)} lines generated)."
                if job.status == "stopped"
                else f"Ready ({len(job.lines)} commentary lines) — press Play or scrub anywhere in sync."
            )
            job.publish("done", {
                "status": job.status,
                "phase": job.phase,
                "ready_to_play": job.ready_to_play,
                "message": job.status_message,
                "merged_audio_url": merged_url,
                "metrics": job.metrics(),
            })
        except Exception as exc:
            log.exception("Job %s failed", job.job_id)
            job.status = "error"
            job.phase = "error"
            job.ready_to_play = True
            job.error = str(exc)
            job.status_message = f"Error: {exc}"
            job.publish("error", {"status": "error", "phase": "error", "ready_to_play": True, "error": str(exc)})

    def _stream_line(self, job: CommentaryJob, moment: KeyMoment,
                     cancel: Optional[threading.Event],
                     cue_start_override: Optional[float] = None,
                     max_cue_end: Optional[float] = None,
                     emit_tokens: bool = True,
                     report_phases: bool = False) -> Optional[Dict[str, Any]]:
        """Generate one line, optionally streaming its tokens to the page, then add TTS and cues.

        Events: ``line_start`` (first token), ``token`` (every piece), ``line``
        (final line with audio and cue times). Returns the serialized line, or
        None if cancelled before any text was produced.
        """
        engine = job.engine
        idx = len(job.lines)  # only this worker appends lines, so the index is stable
        started = False

        # Bail out BEFORE emitting any tokens if too little video remains.
        with job.lock:
            valid_pre = [l for l in job.lines if not l.get("interrupted")]
            last_end_pre = max((l["cue_end_s"] for l in valid_pre), default=0.0)
        if job.video_duration > 0:
            earliest = (
                max(cue_start_override, last_end_pre + 0.2) if (cue_start_override is not None and valid_pre)
                else (cue_start_override if cue_start_override is not None
                      else max(job.clock.position() if job.synced else moment.start_s,
                               last_end_pre + 0.2 if valid_pre else 0.0))
            )
            if earliest >= job.video_duration - 3.2:
                return None

        def cancel_stream() -> None:
            """Notify the browser to discard a partially streamed line."""
            if started:
                job.publish("line_cancel", {"index": idx})

        def on_token(text: str) -> None:
            """Forward a streamed piece; the first one also opens the line."""
            nonlocal started
            if not emit_tokens:
                return
            if not started:
                started = True
                if report_phases:
                    job.set_status("Streaming live commentary...", phase="streaming")
                job.publish("line_start", {
                    "index": idx, "clock": format_clock(moment.peak_s),
                    "time_s": round(moment.peak_s, 2), "excitement": moment.excitement})
            job.publish("token", {"index": idx, "text": text})

        if report_phases:
            job.set_status("Analyzing scene (TimeSformer + Vision LLM)...", phase="analyzing")
        with self.feedback_lock:
            line = engine.comment(moment, on_token=on_token if emit_tokens else None,
                                  cancel=cancel)
        if line is None:
            cancel_stream()
            return None

        with job.lock:
            valid_lines = [l for l in job.lines if not l.get("interrupted")]
            last_cue_end = max((l["cue_end_s"] for l in valid_lines), default=0.0)

        if line.interrupted:
            cue_start = job.clock.position() if job.synced else moment.start_s
        elif cue_start_override is not None:
            cue_start = max(cue_start_override, last_cue_end + 0.2) if valid_lines else cue_start_override
        elif job.synced:
            now = job.clock.position()
            cue_start = max(now, last_cue_end + 0.2) if valid_lines and last_cue_end > now else now
        else:
            cue_start = max(moment.start_s, last_cue_end + 0.2) if valid_lines else moment.start_s

        # Never schedule a line when too little video remains for a full spoken sentence.
        if not line.interrupted and job.video_duration > 0 and cue_start >= job.video_duration - 3.0:
            cancel_stream()
            return None

        slot_budget: Optional[float] = None
        if not line.interrupted:
            upper = max_cue_end
            if job.video_duration > 0:
                upper = min(upper, job.video_duration) if upper is not None else job.video_duration
            if upper is not None:
                slot_budget = max(2.2, upper - cue_start)

        audio_url, audio_dur, dest = None, 0.0, None
        if job.config.get("tts", True) and not line.interrupted:
            if report_phases:
                job.set_status("Synthesizing neural voice...", phase="synthesizing")
            fname = f"line_{idx:04d}.wav"
            dest = os.path.join(job.audio_dir, fname)
            with self._tts_lock:
                audio_dur = synthesize_single_wav(line.text, line.excitement, dest,
                                                  voice_id=job.config.get("tts_voice"),
                                                  max_duration_s=slot_budget)
            if audio_dur > 0:
                audio_url = f"/api/audio/{job.job_id}/{fname}"

        if line.interrupted:
            cue_end = cue_start  # cut by a pause: listed in the feed, never replayed
        else:
            cue_end = cue_start + (audio_dur if audio_dur > 0 else reading_seconds(line.text))
            if job.video_duration > 0:
                cue_end = min(cue_end, job.video_duration)
        if audio_url:
            with job.lock:
                job.audio_segments[idx] = (cue_start, dest)

        item = serialize_line(idx, line, moment, audio_url=audio_url,
                              audio_duration_s=audio_dur, cue_start_s=cue_start,
                              cue_end_s=cue_end)
        with job.lock:
            job.lines.append(item)
            job.moments.append(moment)
        job.publish("line", item)
        job.publish("metrics", job.metrics())
        if report_phases and job.clock.playing:
            job.set_status("Playing — live commentary active.", phase="watching")
        return item

    # ---- Flow 1: playback-synchronised (local video files) -------------- #
    def _run_synced(self, job: CommentaryJob, analyzer: VideoAnalyzer) -> None:
        """Generate commentary only while the page's video plays (until Stop)."""
        cfg = job.config
        window_s = float(cfg.get("window") or 6.0)
        reader = PlaybackReader(analyzer, job.video_source)
        if math.isfinite(reader.duration):
            job.video_duration = reader.duration
        gate = LiveGate(float(cfg.get("live_threshold") or 1.2))
        moments: List[KeyMoment] = []
        commented: Set[int] = set()
        try:
            if job.mode == "highlights":
                job.set_status(
                    "Scanning video for highlight moments...",
                    status="scanning",
                    phase="scanning",
                    ready_to_play=False,
                )
                moments, duration = analyzer.find_highlights(
                    job.video_source, int(cfg.get("max_highlights") or 8),
                    float(cfg.get("min_gap") or 8.0))
                job.video_duration = duration
                job.publish("highlights", {"moments": [
                    {"time_s": round(m.peak_s, 2), "start_s": round(m.start_s, 2),
                     "clock": format_clock(m.peak_s),
                     "excitement": m.excitement} for m in moments]})
                # Pre-generate all highlights right away anchored to moment.start_s so
                # pressing play at 0:00 has 0 ms lag and seeking never cancels audio.
                job.engine.mode = "highlights"
                total = len(moments)
                job.set_status(
                    f"Found {total} highlights — preparing synchronized commentary...",
                    status="running",
                    phase="preparing",
                    ready_to_play=False,
                    progress={"current": 0, "total": total},
                )
                for i, moment in enumerate(moments):
                    if job.halt.is_set():
                        break
                    with job.lock:
                        last_end = max(
                            (l["cue_end_s"] for l in job.lines if not l.get("interrupted")),
                            default=0.0,
                        )
                    if job.video_duration > 0 and max(moment.start_s, last_end + 0.2) >= job.video_duration - 2.0:
                        break
                    job.set_status(
                        f"Preparing highlight {i + 1}/{total} (Vision + Text + Voice)...",
                        phase="preparing",
                        ready_to_play=False,
                        progress={"current": i + 1, "total": total},
                    )
                    job.engine.prepare(moment, job.halt)
                    if job.halt.is_set():
                        break
                    next_bound = (moments[i + 1].start_s - 0.25) if (i + 1 < total) else job.video_duration
                    max_end = min(next_bound, job.video_duration) if (job.video_duration > 0 and next_bound > 0) else (next_bound or None)
                    self._stream_line(
                        job, moment, job.halt,
                        cue_start_override=moment.start_s,
                        max_cue_end=max_end,
                        emit_tokens=False,
                    )
                if not job.halt.is_set():
                    if job.config.get("tts", True) and job.audio_segments:
                        self._publish_merged_audio(job)
                    job.set_status(
                        f"Ready ({len(job.lines)} highlights) — press Play or scrub anywhere in sync.",
                        phase="ready",
                        ready_to_play=True,
                    )
                return

            # Live mode: pre-analyze the opening clip (0.0 -> FIRST_WINDOW_S) so the
            # first announcement starts at 0:00 with 0 ms lag the instant Play is clicked.
            job.engine.mode = "live"
            first_end = min(FIRST_WINDOW_S, window_s)
            if job.video_duration > 0:
                first_end = min(first_end, job.video_duration)
            if first_end >= 0.5 and not job.halt.is_set():
                job.set_status(
                    "Preparing opening live commentary (0:00)...",
                    status="running",
                    phase="preparing",
                    ready_to_play=False,
                    progress={"current": 1, "total": 1},
                )
                reader.seek(0.0)
                reader.advance_to(first_end)
                opening = reader.window(0.0, first_end)
                if opening is not None and not job.halt.is_set():
                    gate.should_comment(opening)
                    self._stream_line(
                        job, opening, job.halt,
                        cue_start_override=0.0,
                        max_cue_end=min(job.video_duration, max(window_s, 6.0)) if job.video_duration > 0 else None,
                        emit_tokens=False,
                    )

            if job.halt.is_set():
                return

            job.set_status(
                "Ready — press Play for live commentary starting at 0:00.",
                status="running",
                phase="ready",
                ready_to_play=True,
            )
            while not job.halt.is_set():
                epoch = job.clock.wait_for_play(job.halt)
                if job.halt.is_set():
                    break
                self._synced_live(job, reader, gate, epoch, window_s)
        finally:
            reader.release()

    def _synced_live(self, job: CommentaryJob, reader: PlaybackReader, gate: LiveGate,
                     epoch: int, window_s: float) -> None:
        """Comment fresh playback windows one at a time without overlapping audio."""
        job.engine.mode = "live"
        gate.reset_quiet()
        job.set_status("Playing — live commentary active.", phase="watching")
        first = min(FIRST_WINDOW_S, window_s)
        w_start = job.clock.position()
        reader.seek(w_start)
        w_end = w_start + first
        while True:
            # Never start generating the next announcement while the previous
            # announcement still has > 1.5 s of speech remaining — prevents
            # overlapping voices and stale backlog buildup.
            with job.lock:
                valid = [l for l in job.lines if not l.get("interrupted")]
                busy_until = max((l["cue_end_s"] for l in valid), default=0.0)
                last_analyzed_end = max((l["end_s"] for l in valid), default=0.0)
            now = job.clock.position()
            if job.video_duration > 0 and max(now, busy_until + 0.2) >= job.video_duration - 3.4:
                job.clock.wait_epoch_change(epoch, job.halt)
                return
            if busy_until - now > 1.8:
                if not job.clock.wait_until(busy_until - 1.8, epoch):
                    return
                now = job.clock.position()
                if now > w_end:
                    # Capture the most recent ~3 s ending at "now" (never starting
                    # back at the end of the previous clip) so the new clip shows
                    # fresh visual progression right before it speaks.
                    fresh_span = min(window_s, 3.0)
                    w_start = max(last_analyzed_end, now - fresh_span)
                    w_end = max(now, w_start + min(FIRST_WINDOW_S, window_s))
                    reader.seek(w_start)

            if not self._follow_playback(job, reader, w_end, epoch):
                return
            moment = reader.window(w_start, w_end)
            if (moment is not None and not self._already_commented(job, w_start, w_end)
                    and gate.should_comment(moment)):
                self._stream_line(job, moment, job.clock.cancel_token(epoch), report_phases=True)
            if job.clock.epoch != epoch:
                return
            if reader.at_end:
                job.clock.wait_epoch_change(epoch, job.halt)
                return
            now = job.clock.position()
            if now - w_end > 1.0:
                # Always stay aligned to the live playhead rather than lagging behind.
                w_start = max(w_end, now - window_s)
                reader.seek(w_start)
                w_end = max(now + 1.0, w_start + window_s)
            else:
                w_start, w_end = w_end, w_end + window_s

    def _follow_playback(self, job: CommentaryJob, reader: PlaybackReader, until: float,
                         epoch: int) -> bool:
        """Decode frames as they are played until playback reaches ``until``.

        Returns False if the epoch ended (pause, seek, stop) first.
        """
        while True:
            now = job.clock.position()
            reader.advance_to(min(now, until))
            if now >= until or reader.at_end:
                return job.clock.epoch == epoch
            if not job.clock.wait_until(min(until, now + 0.25), epoch):
                return False

    @staticmethod
    def _already_commented(job: CommentaryJob, start_s: float, end_s: float) -> bool:
        """True if a finished line already covers this window (replay after a seek back)."""
        with job.lock:
            return any(start_s <= l["time_s"] < end_s and not l.get("interrupted")
                       for l in job.lines)

    def _synced_highlights(self, job: CommentaryJob, moments: List[KeyMoment],
                           commented: Set[int], epoch: int) -> None:
        """Pre-generate each highlight's text + TTS ahead of playback so it plays on cue.

        Because post-game highlights are known up front, generating text and
        Piper audio before the playhead reaches ``moment.start_s`` eliminates
        LLM/TTS lag and keeps every announcement locked to its exact clip.
        """
        job.engine.mode = "highlights"
        pos = job.clock.position()
        for i, moment in enumerate(moments):
            if moment.end_s < pos or i in commented:
                continue  # already passed or already generated (its cue replays on seek)
            with job.lock:
                last_end = max((l["cue_end_s"] for l in job.lines if not l.get("interrupted")),
                               default=0.0)
            if job.video_duration > 0 and max(moment.start_s, last_end + 0.2) >= job.video_duration - 2.0:
                break  # not enough video left to fit another highlight cleanly
            cancel = job.clock.cancel_token(epoch)
            job.engine.prepare(moment, cancel)
            if job.clock.epoch != epoch:
                return
            now = job.clock.position()
            # Anchor cue right at moment.start_s (or now if playback just reached it).
            target_start = moment.start_s if now <= moment.start_s + 1.0 else now
            next_bound = (moments[i + 1].start_s - 0.25) if (i + 1 < len(moments)) else job.video_duration
            max_end = min(next_bound, job.video_duration) if (job.video_duration > 0 and next_bound > 0) else (next_bound or None)
            # Stream tokens live only if playback is already at this highlight;
            # otherwise pre-generate silently so the overlay never spoils future plays.
            live_now = now >= moment.start_s - 0.5
            item = self._stream_line(job, moment, cancel,
                                     cue_start_override=target_start,
                                     max_cue_end=max_end,
                                     emit_tokens=live_now)
            if item and not item["interrupted"]:
                commented.add(i)
            if job.clock.epoch != epoch:
                return
        if job.config.get("tts", True) and job.audio_segments:
            self._publish_merged_audio(job)
        job.set_status("All highlights ready — play or scrub anywhere in sync.")
        job.clock.wait_epoch_change(epoch, job.halt)

    # ---- Flow 2: unsynchronised (webcam, stream URL, unplayable file) ---- #
    def _run_unsynced(self, job: CommentaryJob, analyzer: VideoAnalyzer) -> None:
        """Generate commentary as fast as the frames are read (original behaviour)."""
        cfg = job.config
        if job.mode == "highlights":
            max_h = int(cfg.get("max_highlights") or 8)
            min_gap = float(cfg.get("min_gap") or 8.0)
            job.set_status("Scanning video for key highlight moments...")
            moments, duration = analyzer.find_highlights(job.video_source, max_h, min_gap)
            job.video_duration = duration
            job.status = "running"
            job.status_message = (f"Found {len(moments)} highlight moments in {duration:.1f}s"
                                  f" - generating commentary...")
            job.publish("status", {"status": job.status, "message": job.status_message,
                                   "video_duration": round(duration, 2)})
            for i, moment in enumerate(moments, start=1):
                if job.stop_event.is_set():
                    break
                job.set_status(f"Commenting highlight {i}/{len(moments)}...")
                self._stream_line(job, moment, job.stop_event)
        else:
            window_s = float(cfg.get("window") or 6.0)
            realtime = bool(cfg.get("realtime", False))
            max_sec = cfg.get("max_seconds")
            stop_after = float(max_sec) if max_sec not in (None, "", 0, "0") else None
            job.set_status("Live commentary stream active...", "running")
            # LiveGate sets each window's excitement and decides whether it is
            # commented (energy >= threshold x baseline, or after 2 quiet windows).
            gate = LiveGate(float(cfg.get("live_threshold") or 1.2))
            for moment in analyzer.iter_live_windows(job.video_source, window_s, realtime,
                                                     stop_after):
                if job.stop_event.is_set():
                    break
                job.video_duration = max(job.video_duration, moment.end_s)
                if gate.should_comment(moment):
                    self._stream_line(job, moment, job.stop_event)

    # ---- Feedback & regeneration ---------------------------------------- #
    def list_feedback(self) -> List[Dict[str, Any]]:
        """Return all stored corrections."""
        with self.feedback_lock:
            return list(self.feedback.items)

    def add_feedback(self, original: str, correction: str, actions: str = "",
                     job_id: Optional[str] = None,
                     line_index: Optional[int] = None) -> Dict[str, Any]:
        """Store a correction; if it targets a line, update its text, history and audio."""
        correction = correction.strip()
        if not correction:
            raise ValueError("Correction text cannot be empty.")
        with self.feedback_lock:
            self.feedback.add(original.strip(), correction, actions.strip())
            total = len(self.feedback.items)

        updated_line = None
        merged_url = None
        if job_id is not None and line_index is not None:
            job = self.get_job(job_id)
            if job and 0 <= line_index < len(job.lines):
                with job.lock:
                    item = job.lines[line_index]
                    old_text = item["text"]
                    item["text"] = correction
                    item["corrected"] = True
                    if job.engine and old_text in job.engine.history:
                        history = job.engine.history
                        history[history.index(old_text)] = correction
                    cue_start = item.get("cue_start_s", item["start_s"])
                    excitement = item["excitement"]
                    tts_enabled = bool(job.config.get("tts", True))
                    tts_voice = job.config.get("tts_voice")
                if tts_enabled:
                    fname = f"line_{line_index:04d}_v{int(time.time() * 1000)}.wav"
                    dest = os.path.join(job.audio_dir, fname)
                    with self._tts_lock:
                        dur = synthesize_single_wav(correction, excitement, dest, voice_id=tts_voice)
                    if dur > 0:
                        with job.lock:
                            job.audio_segments[line_index] = (cue_start, dest)
                            item["audio_url"] = f"/api/audio/{job.job_id}/{fname}"
                            item["audio_duration_s"] = round(dur, 2)
                            item["cue_end_s"] = round(cue_start + dur, 2)
                        merged_url = job.rebuild_merged_audio()
                with job.lock:
                    updated_line = dict(job.lines[line_index])
                job.publish("line_updated", {
                    "line": updated_line,
                    "merged_audio_url": merged_url or job.merged_audio_url,
                })

        return {
            "ok": True,
            "feedback_count": total,
            "line": updated_line,
            "merged_audio_url": merged_url,
        }

    def delete_feedback(self, index: int) -> Dict[str, Any]:
        """Delete one stored correction and rewrite ``feedback.jsonl``."""
        with self.feedback_lock:
            if not (0 <= index < len(self.feedback.items)):
                raise IndexError("Feedback index out of range.")
            self.feedback.items.pop(index)
            with open(self.feedback.path, "w", encoding="utf-8") as fh:
                for it in self.feedback.items:
                    fh.write(json.dumps(it, ensure_ascii=False) + "\n")
            return {"ok": True, "feedback_count": len(self.feedback.items)}

    def regenerate_line(self, job_id: str, line_index: int) -> Dict[str, Any]:
        """Re-run CommentaryEngine on an existing moment using the latest feedback."""
        job = self.get_job(job_id)
        if not job or not (0 <= line_index < len(job.moments)):
            raise ValueError("Line not found for regeneration.")
        if not job.engine:
            raise ValueError("Commentary engine is not initialized for this job.")

        moment = job.moments[line_index]
        with self.feedback_lock:
            new_line = job.engine.comment(moment)

        old_item = job.lines[line_index]
        cue_start = old_item.get("cue_start_s", moment.start_s)
        audio_url = old_item.get("audio_url")
        audio_dur = old_item.get("audio_duration_s", 0.0)
        merged_url = job.merged_audio_url
        if bool(job.config.get("tts", True)):
            fname = f"line_{line_index:04d}_r{int(time.time() * 1000)}.wav"
            dest = os.path.join(job.audio_dir, fname)
            with self._tts_lock:
                dur = synthesize_single_wav(
                    new_line.text, new_line.excitement, dest,
                    voice_id=job.config.get("tts_voice"))
            if dur > 0:
                audio_dur = dur
                with job.lock:
                    job.audio_segments[line_index] = (cue_start, dest)
                audio_url = f"/api/audio/{job.job_id}/{fname}"
                merged_url = job.rebuild_merged_audio()

        cue_end = (cue_start + audio_dur) if audio_dur > 0 else max(moment.end_s, cue_start + 4.5)
        updated = serialize_line(
            line_index, new_line, moment,
            audio_url=audio_url,
            audio_duration_s=audio_dur,
            cue_start_s=cue_start,
            cue_end_s=cue_end,
        )
        with job.lock:
            job.lines[line_index] = updated
        job.publish("line_updated", {"line": updated, "merged_audio_url": merged_url})
        job.publish("metrics", job.metrics())
        return {"ok": True, "line": updated, "merged_audio_url": merged_url}


# --------------------------------------------------------------------------- #
# HTTP request handler
# --------------------------------------------------------------------------- #
def make_handler(ctrl: DashboardController):
    """Create a ``BaseHTTPRequestHandler`` subclass bound to ``ctrl``."""

    class Handler(BaseHTTPRequestHandler):
        """Serves the dashboard page, the REST API, media files and SSE events."""

        protocol_version = "HTTP/1.1"

        def log_message(self, fmt: str, *args) -> None:
            """Route request logs to the debug logger instead of stderr."""
            log.debug("%s - " + fmt, self.address_string(), *args)

        def _send_json(self, payload: Any, status: int = 200) -> None:
            """Send a JSON response."""
            body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def _read_json(self) -> Dict[str, Any]:
            """Read a JSON object body (raises ValueError if it is invalid or too big)."""
            length = int(self.headers.get("Content-Length") or 0)
            if length > MAX_JSON_BYTES:
                raise ValueError("Request body too large.")
            raw = self.rfile.read(length) if length else b"{}"
            data = json.loads(raw.decode("utf-8"))
            if not isinstance(data, dict):
                raise ValueError("JSON object expected.")
            return data

        def _send_file_range(self, path: str, content_type: Optional[str] = None,
                             download_name: Optional[str] = None) -> None:
            """Send a file, honouring HTTP ``Range`` requests (needed for seeking)."""
            if not os.path.isfile(path):
                self._send_json({"error": "File not found"}, HTTPStatus.NOT_FOUND)
                return
            size = os.path.getsize(path)
            ctype = content_type or mimetypes.guess_type(path)[0] or "application/octet-stream"
            range_hdr = self.headers.get("Range")
            start, end = 0, size - 1
            status = HTTPStatus.OK
            if range_hdr and range_hdr.startswith("bytes="):
                m = re.match(r"bytes=(\d*)-(\d*)", range_hdr)
                if m:
                    if m.group(1):
                        start = int(m.group(1))
                    if m.group(2):
                        end = min(int(m.group(2)), size - 1)
                    if start >= size or start > end:
                        self.send_response(HTTPStatus.REQUESTED_RANGE_NOT_SATISFIABLE)
                        self.send_header("Content-Range", f"bytes */{size}")
                        self.end_headers()
                        return
                    status = HTTPStatus.PARTIAL_CONTENT

            length = end - start + 1
            self.send_response(status)
            self.send_header("Content-Type", ctype)
            self.send_header("Accept-Ranges", "bytes")
            self.send_header("Content-Length", str(length))
            if status == HTTPStatus.PARTIAL_CONTENT:
                self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
            if download_name:
                self.send_header("Content-Disposition", f'attachment; filename="{download_name}"')
            self.end_headers()
            try:
                with open(path, "rb") as fh:
                    fh.seek(start)
                    remaining = length
                    while remaining > 0:
                        chunk = fh.read(min(65536, remaining))
                        if not chunk:
                            break
                        self.wfile.write(chunk)
                        remaining -= len(chunk)
            except (BrokenPipeError, ConnectionResetError):
                pass

        # ---- GET -------------------------------------------------------- #
        def do_GET(self) -> None:
            """Dispatch GET requests (page, health, feedback, job, events, media)."""
            parsed = urlparse(self.path)
            path = parsed.path

            if path in ("/", "/index.html"):
                self._send_file_range(UI_HTML_PATH, "text/html; charset=utf-8")
                return

            if path == "/api/health":
                self._send_json(ctrl.health())
                return

            if path == "/api/feedback":
                self._send_json({"items": ctrl.list_feedback()})
                return

            m = re.match(r"^/api/job/([A-Za-z0-9_-]+)$", path)
            if m:
                job = ctrl.get_job(m.group(1))
                if not job:
                    self._send_json({"error": "Job not found"}, HTTPStatus.NOT_FOUND)
                    return
                self._send_json(job.snapshot())
                return

            m = re.match(r"^/api/events/([A-Za-z0-9_-]+)$", path)
            if m:
                self._handle_sse(m.group(1))
                return

            m = re.match(r"^/api/video/([A-Za-z0-9_-]+)$", path)
            if m:
                job = ctrl.get_job(m.group(1))
                if not job or not job.video_playable:
                    self._send_json({"error": "Video not available"}, HTTPStatus.NOT_FOUND)
                    return
                self._send_file_range(job.video_source)
                return

            m = re.match(r"^/api/audio/([A-Za-z0-9_-]+)/([A-Za-z0-9._-]+)$", path)
            if m:
                job = ctrl.get_job(m.group(1))
                if not job:
                    self._send_json({"error": "Job not found"}, HTTPStatus.NOT_FOUND)
                    return
                audio_path = os.path.join(job.audio_dir, os.path.basename(m.group(2)))
                self._send_file_range(audio_path, "audio/wav")
                return

            m = re.match(r"^/api/download/([A-Za-z0-9_-]+)/(text|audio)$", path)
            if m:
                job = ctrl.get_job(m.group(1))
                if not job:
                    self._send_json({"error": "Job not found"}, HTTPStatus.NOT_FOUND)
                    return
                if m.group(2) == "text":
                    content = "\n".join(
                        f"[{l['clock']}] {l['text']}{' ...' if l.get('interrupted') else ''}"
                        for l in job.lines) + "\n"
                    body = content.encode("utf-8")
                    self.send_response(HTTPStatus.OK)
                    self.send_header("Content-Type", "text/plain; charset=utf-8")
                    self.send_header("Content-Disposition", 'attachment; filename="commentary_output.txt"')
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                else:
                    if not job.merged_audio_path or not os.path.isfile(job.merged_audio_path):
                        self._send_json({"error": "No merged audio available"}, HTTPStatus.NOT_FOUND)
                        return
                    self._send_file_range(job.merged_audio_path, "audio/wav", "commentary_audio.wav")
                return

            self._send_json({"error": "Not found"}, HTTPStatus.NOT_FOUND)

        def _handle_sse(self, job_id: str) -> None:
            """Stream a job's events (snapshot, status, line_start, token, line, ...)."""
            job = ctrl.get_job(job_id)
            if not job:
                self._send_json({"error": "Job not found"}, HTTPStatus.NOT_FOUND)
                return

            # Send every small token event at once instead of letting TCP batch them.
            self.connection.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", "text/event-stream; charset=utf-8")
            self.send_header("Cache-Control", "no-cache")
            self.send_header("Connection", "keep-alive")
            self.end_headers()

            q = job.subscribe()
            try:
                # Send initial snapshot so reconnecting clients stay in sync.
                self._write_sse("snapshot", job.snapshot())
                while True:
                    try:
                        event, data = q.get(timeout=15)
                        self._write_sse(event, data)
                        if event in ("done", "error"):
                            break
                    except queue.Empty:
                        self.wfile.write(b": keepalive\n\n")
                        self.wfile.flush()
            except (BrokenPipeError, ConnectionResetError):
                pass
            finally:
                job.unsubscribe(q)

        def _write_sse(self, event: str, data: Dict[str, Any]) -> None:
            """Write one named SSE event."""
            msg = f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"
            self.wfile.write(msg.encode("utf-8"))
            self.wfile.flush()

        # ---- POST ------------------------------------------------------- #
        def do_POST(self) -> None:
            """Dispatch POST requests (upload, start, stop, playback, feedback, regenerate)."""
            path = urlparse(self.path).path
            try:
                if path == "/api/upload":
                    length = int(self.headers.get("Content-Length") or 0)
                    if length <= 0:
                        self._send_json({"error": "Empty upload"}, HTTPStatus.BAD_REQUEST)
                        return
                    filename = unquote(self.headers.get("X-Filename") or "video.mp4")
                    data = self.rfile.read(length)
                    self._send_json(ctrl.save_upload(filename, data))
                    return

                if path == "/api/start":
                    cfg = self._read_json()
                    job = ctrl.start_job(cfg)
                    self._send_json(job.snapshot())
                    return

                if path == "/api/stop":
                    stopped = ctrl.stop_active()
                    self._send_json({"ok": True, "stopped": stopped})
                    return

                m = re.match(r"^/api/playback/([A-Za-z0-9_-]+)$", path)
                if m:
                    ok = ctrl.playback(m.group(1), self._read_json())
                    self._send_json({"ok": ok})
                    return

                if path == "/api/feedback":
                    body = self._read_json()
                    res = ctrl.add_feedback(
                        original=str(body.get("original", "")),
                        correction=str(body.get("correction", "")),
                        actions=str(body.get("actions", "")),
                        job_id=body.get("job_id"),
                        line_index=body.get("line_index"),
                    )
                    self._send_json(res)
                    return

                if path == "/api/regenerate":
                    body = self._read_json()
                    res = ctrl.regenerate_line(str(body["job_id"]), int(body["line_index"]))
                    self._send_json(res)
                    return

                self._send_json({"error": "Not found"}, HTTPStatus.NOT_FOUND)
            except (ValueError, KeyError, IndexError) as exc:
                self._send_json({"error": str(exc)}, HTTPStatus.BAD_REQUEST)
            except Exception as exc:
                log.exception("POST %s failed", path)
                self._send_json({"error": str(exc)}, HTTPStatus.INTERNAL_SERVER_ERROR)

        # ---- DELETE ----------------------------------------------------- #
        def do_DELETE(self) -> None:
            """Delete a stored correction (``/api/feedback/<index>``)."""
            path = urlparse(self.path).path
            m = re.match(r"^/api/feedback/(\d+)$", path)
            if m:
                try:
                    self._send_json(ctrl.delete_feedback(int(m.group(1))))
                except IndexError as exc:
                    self._send_json({"error": str(exc)}, HTTPStatus.NOT_FOUND)
                return
            self._send_json({"error": "Not found"}, HTTPStatus.NOT_FOUND)

    return Handler


def serve(host: str = "127.0.0.1", port: int = 8000, feedback_file: str = "feedback.jsonl",
          ollama_host: Optional[str] = None,
          tuning: Optional[Dict[str, Any]] = None) -> None:
    """Run the dashboard until Ctrl+C (used by ``main.py --ui`` and ``main()``)."""
    ctrl = DashboardController(feedback_file, ollama_host, tuning=tuning)
    server = ThreadingHTTPServer((host, port), make_handler(ctrl))
    shown = "localhost" if host in ("127.0.0.1", "0.0.0.0") else host
    print(f"Dashboard ready: open http://{shown}:{server.server_port}/ in a browser "
          f"(Ctrl+C to stop).", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        log.info("Shutting down dashboard...")
    finally:
        ctrl.stop_active()
        server.server_close()


def main() -> None:
    """Standalone entry point: ``python -m commentator.web.dashboard [--host ...] [--port ...]``."""
    p = argparse.ArgumentParser(description="Sports Commentator Web Dashboard")
    p.add_argument("--host", default="127.0.0.1",
                   help="Bind address (default: 127.0.0.1; 0.0.0.0 exposes it to the network)")
    p.add_argument("--port", type=int, default=8000, help="Port (default: 8000)")
    p.add_argument("--feedback-file", default="feedback.jsonl",
                   help="Path to feedback.jsonl (default: feedback.jsonl)")
    p.add_argument("--ollama-host", default=None,
                   help="Ollama server URL (default: $OLLAMA_HOST or http://localhost:11434)")
    # Backend-only tuning knobs (hidden from the browser UI)
    p.add_argument("--max-highlights", type=int, default=DEFAULT_TUNING["max_highlights"],
                   help="Highlights mode: maximum moments (default: 6)")
    p.add_argument("--min-gap", type=float, default=DEFAULT_TUNING["min_gap"],
                   help="Highlights mode: minimum seconds between peaks (default: 8.0)")
    p.add_argument("--clip-seconds", type=float, default=DEFAULT_TUNING["clip_seconds"],
                   help="Highlights mode: clip length around each peak (default: 6.0)")
    p.add_argument("--window", type=float, default=DEFAULT_TUNING["window"],
                   help="Live mode: analysis window seconds (default: 6.0)")
    p.add_argument("--live-threshold", type=float, default=DEFAULT_TUNING["live_threshold"],
                   help="Live mode: motion energy threshold multiplier (default: 1.2)")
    p.add_argument("--max-seconds", type=float, default=DEFAULT_TUNING["max_seconds"],
                   help="Live mode: optional duration cap for streams/webcams")
    p.add_argument("--realtime", action="store_true",
                   help="Live mode (unsynced): pace output to video clock")
    p.add_argument("-v", "--verbose", action="store_true", help="Debug logging")
    args = p.parse_args()

    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(levelname)s %(name)s: %(message)s",
    )
    tuning = {
        "max_highlights": args.max_highlights,
        "min_gap": args.min_gap,
        "clip_seconds": args.clip_seconds,
        "window": args.window,
        "live_threshold": args.live_threshold,
        "max_seconds": args.max_seconds,
        "realtime": args.realtime,
    }
    serve(args.host, args.port, args.feedback_file, args.ollama_host, tuning=tuning)


if __name__ == "__main__":
    main()
