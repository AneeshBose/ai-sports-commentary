"""LLM access for the Sports Commentator project (CS05).

Two open-source LLMs are served locally by `Ollama <https://ollama.com>`_ and are
called through its REST API (no API key needed):

* ``SceneAnalyst`` - a *vision-language* model (default ``gemma3:12b``) that looks
  at key-frames and writes an objective description of the scene.
* ``CommentatorLLM`` - a *text* model (default ``llama3.1:8b``) that turns the
  structured match data into energetic commentary, **streamed token by token**.

Both classes share ``OllamaClient``. Its ``chat_stream`` method yields text pieces
as Ollama generates them and stops as soon as a cancel event is set (the HTTP
connection is closed, which also makes Ollama stop generating). When Ollama is
unreachable ``LLMUnavailable`` is raised so the caller can fall back to a
rule-based template.
"""

import base64
import json
import logging
import os
import re
import threading
from typing import Dict, Iterator, List, Optional

import requests

log = logging.getLogger("commentator.llm")

DEFAULT_HOST = "http://localhost:11434"
# How long Ollama keeps a model in (GPU) memory after the last request. Keeping
# both models loaded avoids a multi-second reload in the middle of a match.
KEEP_ALIVE = "30m"


class LLMUnavailable(RuntimeError):
    """Raised when the Ollama server or the requested model cannot be used."""


def normalize_host(host: Optional[str]) -> str:
    """Return a full ``http(s)://host:port`` URL for an Ollama host string.

    Accepts the same forms as the ``OLLAMA_HOST`` environment variable
    (``"0.0.0.0:11434"``, ``"myserver"``, ``"https://host"``). ``None`` falls back
    to ``$OLLAMA_HOST`` and then to ``http://localhost:11434``.
    """
    host = (host or os.environ.get("OLLAMA_HOST") or DEFAULT_HOST).strip().rstrip("/")
    if not re.match(r"^https?://", host):
        host = "http://" + host
    host = host.replace("//0.0.0.0", "//127.0.0.1")
    if not re.search(r":\d+$", host):
        host += ":11434"
    return host


class OllamaClient:
    """Minimal streaming client for Ollama's ``/api/chat`` endpoint."""

    def __init__(self, model: str, host: Optional[str] = None, temperature: float = 0.7,
                 timeout: float = 180.0):
        """Create a client bound to one model.

        Args:
            model: Ollama model tag, e.g. ``"llama3.1:8b"``.
            host: Ollama server URL (see :func:`normalize_host`).
            temperature: Sampling temperature.
            timeout: Seconds to wait for the next streamed piece (the first piece
                can take long while Ollama loads the model).

        An optional bearer token for a protected remote server can be supplied via
        the ``OLLAMA_API_KEY`` environment variable (never hard-coded).
        """
        self.model = model
        self.host = normalize_host(host)
        self.temperature = temperature
        self.timeout = timeout
        self.session = requests.Session()
        if re.match(r"^https?://(localhost|127\.0\.0\.1)", self.host):
            self.session.trust_env = False  # never route local calls via a proxy
        key = os.environ.get("OLLAMA_API_KEY")
        if key:
            self.session.headers["Authorization"] = f"Bearer {key}"

    def is_ready(self) -> bool:
        """Return True if the server answers and the model is already pulled."""
        try:
            r = self.session.get(f"{self.host}/api/tags", timeout=5)
            r.raise_for_status()
            names = [m.get("name", "") for m in r.json().get("models", [])]
        except (requests.RequestException, ValueError):
            return False
        wanted = self.model if ":" in self.model else self.model + ":latest"
        return any(n == wanted or n == self.model for n in names)

    def warm_up(self) -> bool:
        """Load the model into memory now (an empty chat request does exactly that).

        Called in a background thread at start-up so the first commentary line is
        not delayed by model loading. Errors are ignored (returns False).
        """
        payload = {"model": self.model, "messages": [], "keep_alive": KEEP_ALIVE}
        try:
            r = self.session.post(f"{self.host}/api/chat", json=payload, timeout=self.timeout)
            return r.ok
        except requests.RequestException:
            return False

    def chat_stream(self, system: str, user: str, images: Optional[List[bytes]] = None,
                    max_tokens: int = 200,
                    cancel: Optional[threading.Event] = None,
                    history: Optional[List[Dict[str, str]]] = None) -> Iterator[str]:
        """Send one chat turn and yield the answer piece by piece (token level).

        Ollama answers with one JSON object per line (NDJSON); each carries the
        next few characters in ``message.content`` and the last one has
        ``"done": true``.

        Args:
            system: System prompt.
            user: User prompt.
            images: Optional JPEG byte strings (vision models only).
            max_tokens: Upper bound on generated tokens.
            cancel: If this event becomes set, streaming stops immediately and the
                connection is closed (Ollama then stops generating).
            history: Optional prior ``{"role": "user"|"assistant", "content": ...}``
                turns for multi-turn conversational continuity.

        Raises:
            LLMUnavailable: on connection problems, HTTP errors or empty output.
        """
        message = {"role": "user", "content": user}
        if images:
            message["images"] = [base64.b64encode(b).decode("ascii") for b in images]
        messages = [{"role": "system", "content": system}]
        if history:
            messages.extend(history)
        messages.append(message)
        payload = {
            "model": self.model,
            "stream": True,
            "keep_alive": KEEP_ALIVE,
            "messages": messages,
            "options": {"temperature": self.temperature, "num_predict": max_tokens},
        }
        try:
            r = self.session.post(f"{self.host}/api/chat", json=payload, stream=True,
                                  timeout=(5, self.timeout))
            r.raise_for_status()
        except requests.RequestException as exc:
            raise LLMUnavailable(f"{self.model} @ {self.host}: {exc}") from exc
        produced = False
        try:
            for raw in r.iter_lines():
                if cancel is not None and cancel.is_set():
                    return  # the finally-block closes the connection
                if not raw:
                    continue
                try:
                    data = json.loads(raw)
                except ValueError as exc:
                    raise LLMUnavailable(f"{self.model}: bad stream data {raw[:80]!r}") from exc
                if "error" in data:
                    raise LLMUnavailable(f"{self.model}: {data['error']}")
                piece = data.get("message", {}).get("content", "")
                if piece:
                    produced = True
                    yield piece
                if data.get("done"):
                    break
        except requests.RequestException as exc:
            raise LLMUnavailable(f"{self.model} @ {self.host}: {exc}") from exc
        finally:
            r.close()
        if not produced and not (cancel is not None and cancel.is_set()):
            raise LLMUnavailable(f"{self.model} returned an empty answer")

    def chat(self, system: str, user: str, images: Optional[List[bytes]] = None,
             max_tokens: int = 200, cancel: Optional[threading.Event] = None) -> str:
        """Non-incremental convenience wrapper: collect the whole streamed answer."""
        return "".join(self.chat_stream(system, user, images, max_tokens, cancel)).strip()


# --------------------------------------------------------------------------- #
# Role 1: vision-language scene analyst
# --------------------------------------------------------------------------- #
SCENE_SYSTEM = (
    "You are a precise sports video analyst shown consecutive chronological frames "
    "from one short clip. Write ONLY 2 concise, plain factual sentences with NO "
    "preamble, NO frame numbers, and NO bullet points. Always start by naming the "
    "sport and the primary visible action of the scene, then describe the "
    "surrounding players' actual visible positions and movement across the playing "
    "area. Describe ONLY completed or directly visible body posture and movement "
    "(e.g., crouched, standing, swinging, following through, running, turning) — "
    "NEVER describe intent, anticipation, or future actions (never say 'prepares "
    "to receive', 'ready to catch', 'about to', or 'trying to'). Use natural "
    "sport-specific roles (batter, catcher, umpire, batsman, bowler, fielder, "
    "goalkeeper, striker) with uniform colour when helpful — never use awkward "
    "labels like 'kit athlete', and omit jersey numbers completely. Only mention "
    "the ball if clearly visible. Never infer off-screen events, names, or scores."
)


class SceneAnalyst:
    """LLM #1 - turns key-frames into a factual scene description."""

    def __init__(self, client: OllamaClient):
        """Wrap an :class:`OllamaClient` that points at a vision-capable model."""
        self.client = client

    def describe(self, keyframes_jpeg: List[bytes], action_hint: str = "",
                 surface: str = "", sport: str = "",
                 cancel: Optional[threading.Event] = None,
                 prev_scene: str = "",
                 prev_frame: Optional[bytes] = None) -> str:
        """Describe the frames (or how player posture/positions changed since the previous clip).

        Args:
            keyframes_jpeg: JPEG key-frames in temporal order.
            action_hint: Optional high-confidence TimeSformer label.
            sport: Sport named by the user (``--sport``), if known.
            surface: Dominant lower-frame colour measured from pixels (see
                ``video_analyzer.describe_colour``), provided as a soft hint.
            cancel: Optional event that aborts the request (player pause / seek).
            prev_scene: Non-empty flags follow-up mode (text is not echoed).
            prev_frame: Final JPEG key-frame from the preceding moment so the
                vision model can directly compare BEFORE vs. AFTER.
        """
        images = list(keyframes_jpeg)
        if prev_frame and prev_scene:
            images = [prev_frame] + images
            n_total = len(images)
            prompt = (
                f"The first image is the earlier moment; images 2 to {n_total} "
                f"are the new moment right after it. Describe strictly what is "
                f"happening in images 2 to {n_total} and how each visible athlete's "
                f"posture or location changed from the first image."
            )
        elif prev_scene:
            prompt = (
                "These frames continue the previous play. Describe strictly the "
                "athletes' current posture, movement, and positions visible now."
            )
        else:
            prompt = (
                "Describe the athletes' positions, posture, equipment, and movement "
                "across these chronological frames from a sports broadcast."
            )

        if sport:
            prompt += f" The sport is {sport}."
        if surface and not prev_scene:
            prompt += (f" Lower-frame colour hint: {surface}. Only mention the "
                       f"playing surface if clearly visible.")
        if action_hint and not prev_scene:
            prompt += f" A video classifier suggests the action may be: {action_hint}."
        return self.client.chat(SCENE_SYSTEM, prompt, images=images,
                                max_tokens=160, cancel=cancel)


# --------------------------------------------------------------------------- #
# Role 2: text commentator
# --------------------------------------------------------------------------- #
class CommentatorLLM:
    """LLM #2 - writes the commentary line from structured match data."""

    def __init__(self, client: OllamaClient):
        """Wrap an :class:`OllamaClient` that points at a text model."""
        self.client = client

    def stream(self, system: str, user: str, max_tokens: int = 100,
               cancel: Optional[threading.Event] = None,
               history: Optional[List[Dict[str, str]]] = None) -> Iterator[str]:
        """Generate one commentary passage, yielding it token by token."""
        return self.client.chat_stream(system, user, max_tokens=max_tokens,
                                       cancel=cancel, history=history)
