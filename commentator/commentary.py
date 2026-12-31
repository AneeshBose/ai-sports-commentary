"""Commentary generation for the Sports Commentator project (CS05).

Pipeline for one key moment (see ``CommentaryEngine``):

    prepare():  clip frames --(TimeSformer)--> action labels
                key-frames + measured surface colour --(LLM #1: vision)--> scene
    comment():  scene + actions + motion excitement + video clock + sport
                + recent commentary + user corrections
                      --(LLM #2: text, streamed token by token)--> commentary

``prepare`` and ``comment`` are separate so the synchronised player can analyse
a highlight *before* playback reaches it and stream only the text at the right
moment. Both accept a cancel event (pause / seek). If an LLM is unreachable the
engine degrades gracefully (see ``template_line``).
"""

import json
import logging
import re
import threading
import time
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Tuple

from commentator.llm_clients import CommentatorLLM, LLMUnavailable, SceneAnalyst
from commentator.video_analyzer import ActionRecognizer, KeyMoment

log = logging.getLogger("commentator.engine")

# --------------------------------------------------------------------------- #
# Prompt templates
# --------------------------------------------------------------------------- #
COMMENTATOR_SYSTEM = (
    "You are an engaging, charismatic live TV sports broadcaster. Output ONLY "
    "the exact words you speak on air — natural, vivid broadcast speech.\n"
    "Voice & Continuity:\n"
    "- Speak with human rhythm and contractions (he's, that's, look at) matched to "
    "DELIVERY TONE (calm and observant at 1-2, animated at 3, high-energy at 4-5).\n"
    "- Continue smoothly from your previous turn as one ongoing broadcast; vary "
    "your opening words and sentence structure every time.\n"
    "STRICT FACTUAL GROUNDING (follow literally):\n"
    "- Lead with the sport's headline play and overall scene unfolding (e.g., the "
    "batter at home plate, the batsman at the crease): narrate ONLY the actions, "
    "movements, and positions explicitly written in WHAT HAPPENED NEXT. Do NOT add "
    "unseen plays, extra fielders, or unseen outcomes.\n"
    "- Use natural broadcast role names native to SPORT (such as 'the batter', "
    "'the batsman in blue', 'the catcher', 'the fielder') — NEVER robotic phrasing "
    "like 'kit athlete' or 'the red kit'. NEVER mention jersey numbers, player "
    "names, team names, scores, or counts.\n"
    "- Use vocabulary strictly native to the sport shown in WHAT HAPPENED NEXT "
    "and SPORT (e.g., cricket uses batsman, crease, wicket, delivery, fielder — "
    "never football phrases like 'at his feet').\n"
    "- Only mention a playing surface if WHAT HAPPENED NEXT states it.\n"
    "- Never describe the clock as time remaining or a countdown.\n"
    "- No stage directions, no emojis, no hashtags, no quotation marks."
)

EXCITEMENT_TONE = {
    1: "1/5 — Calm, warm, observant colour commentary (relaxed conversational pace).",
    2: "2/5 — Engaged and flowing, building rhythm as the play develops.",
    3: "3/5 — Animated and energetic, crisp emphasis with rising momentum!",
    4: "4/5 — Thrilling, urgent, high-energy broadcast call with real punch!",
    5: "5/5 — Electric, roaring, peak-hype stadium delivery — pure adrenaline!",
}

MODE_STYLE = {
    "live": ("LIVE play-by-play: present tense, 1 crisp spoken broadcast sentence "
             "(10 to 16 words total — tight, energetic, fits the live action)."),
    "highlights": ("POST-GAME HIGHLIGHT recap: vivid broadcast call, 1 to 2 punchy "
                   "sentences (14 to 22 words total — dramatic and accurate)."),
}

COMMENTATOR_USER = """MODE: {style}
DELIVERY TONE: {tone}
SPORT: {sport}
VIDEO CLOCK (minutes:seconds elapsed): {clock}
LOWER-FRAME COLOUR HINT: {surface}
WHAT HAPPENED NEXT (ONLY source of truth — do not invent actions outside this):
{scene}
{action_line}{continuity}{feedback}
Deliver one strictly accurate, expressive on-air line:"""


# --------------------------------------------------------------------------- #
# Data classes
# --------------------------------------------------------------------------- #
@dataclass
class CommentaryLine:
    """One generated commentary entry.

    Attributes:
        time_s: Video time of the moment (seconds).
        clock: Game clock string (``mm:ss``) shown to the viewer.
        text: The commentary (possibly cut short if ``interrupted``).
        excitement: Excitement level 1..5 (also drives TTS speed).
        actions: TimeSformer labels used for this line.
        scene: Vision-LLM scene description (may be empty).
        latency_s: Seconds from the start of processing to the last token.
        first_token_s: Seconds from the start of text generation to the first
            streamed token (``None`` for template lines).
        source: ``"llm"`` or ``"template"`` (fallback).
        interrupted: True if playback paused / seeked while the line streamed.
    """

    time_s: float
    clock: str
    text: str
    excitement: int
    actions: List[Tuple[str, float]] = field(default_factory=list)
    scene: str = ""
    latency_s: float = 0.0
    first_token_s: Optional[float] = None
    source: str = "llm"
    interrupted: bool = False


# --------------------------------------------------------------------------- #
# Clock helper
# --------------------------------------------------------------------------- #
def format_clock(seconds: float) -> str:
    """Format seconds as ``mm:ss`` (``hh:mm:ss`` above one hour)."""
    s = int(max(0, seconds))
    h, rem = divmod(s, 3600)
    m, sec = divmod(rem, 60)
    return f"{h}:{m:02d}:{sec:02d}" if h else f"{m:02d}:{sec:02d}"


# --------------------------------------------------------------------------- #
# User feedback
# --------------------------------------------------------------------------- #
class FeedbackStore:
    """Persists user corrections and feeds them back into future prompts.

    Each correction is one JSON line in ``path`` (default ``feedback.jsonl`` in the
    working directory). The most recent corrections are injected into the
    commentator prompt as style examples, so quality improves between runs
    without any model re-training.
    """

    def __init__(self, path: str = "feedback.jsonl"):
        """Load existing corrections from ``path`` if the file exists."""
        self.path = path
        self.items: List[Dict] = []
        try:
            with open(path, "r", encoding="utf-8") as fh:
                self.items = [json.loads(line) for line in fh if line.strip()]
        except FileNotFoundError:
            pass
        except (OSError, ValueError) as exc:
            log.warning("Could not read feedback file %s: %s", path, exc)

    def add(self, original: str, correction: str, actions: str = "") -> None:
        """Record a correction (and append it to the file)."""
        item = {"original": original, "correction": correction, "actions": actions}
        self.items.append(item)
        try:
            with open(self.path, "a", encoding="utf-8") as fh:
                fh.write(json.dumps(item, ensure_ascii=False) + "\n")
        except OSError as exc:
            log.warning("Could not save feedback: %s", exc)

    def prompt_block(self, n: int = 4) -> str:
        """Return the last ``n`` corrections formatted for the prompt."""
        recent = self.items[-n:]
        if not recent:
            return ""
        lines = ["USER CORRECTIONS (imitate the corrected style, do not copy):"]
        for it in recent:
            lines.append(f'- Instead of: "{it["original"]}"  prefer: "{it["correction"]}"')
        return "\n".join(lines) + "\n"


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #
def infer_sport(configured: str, actions: List[Tuple[str, float]], scene: str = "") -> str:
    """Resolve the active sport from user input, confident TimeSformer labels, or scene."""
    keywords = (
        ("cricket", "cricket"), ("baseball", "baseball"), ("softball", "softball"),
        ("volleyball", "volleyball"), ("basketball", "basketball"), ("tennis", "tennis"),
        ("badminton", "badminton"), ("hockey", "hockey"), ("soccer", "football"),
        ("football", "football"), ("rugby", "rugby"), ("golf", "golf"),
        ("boxing", "boxing"), ("swimming", "swimming"),
    )
    detected = ""
    if actions and actions[0][1] >= 0.60:
        top = actions[0][0].lower()
        for kw, canonical in keywords:
            if kw in top:
                detected = canonical
                break
    if not detected and scene:
        low = scene.lower()
        for kw, canonical in keywords:
            if kw in low:
                detected = canonical
                break
    # If the user left sport blank (or TimeSformer is >=85% certain of a different
    # sport, e.g. user left a default value), prefer the detected sport.
    if not configured or configured.startswith("unknown"):
        return detected or "sport shown in scene"
    if detected and actions and actions[0][1] >= 0.85 and detected != configured.lower():
        return detected
    return configured


def actions_to_text(actions: List[Tuple[str, float]], min_prob: float = 0.10) -> str:
    """Format TimeSformer predictions for the prompt (flags low confidence)."""
    kept = [(a, p) for a, p in actions if p >= min_prob]
    if not kept:
        return "unknown (no confident action label)"
    text = ", ".join(f"{a} ({p:.0%})" for a, p in kept)
    if kept[0][1] < 0.25:
        text += " [low confidence]"
    return text


class StreamCleaner:
    """Cleans LLM output *incrementally* so it can be shown token by token.

    It removes markdown symbols and quotation marks, drops a leading role prefix
    such as ``"Commentator:"`` (the first 15 characters are held back until this
    is decided), collapses whitespace and stops after ``max_sentences`` sentences;
    ``done`` then becomes True so the caller can cancel the generation.
    """

    PREFIX_RE = re.compile(r"^\s*(commentator|commentary|announcer)\s*[:\-]\s*", re.I)
    DROP_CHARS = str.maketrans("", "", '*_`#"')
    HOLD_CHARS = 15

    def __init__(self, max_sentences: int = 2):
        """Create a cleaner that lets at most ``max_sentences`` sentences through."""
        self.max_sentences = max_sentences
        self.sentences = 0
        self.done = False
        self.text = ""            # everything emitted so far
        self._head = ""           # text held back until the role prefix is decided
        self._head_done = False
        self._pending_end = False  # previous character was . ! or ?
        self._space = False        # a collapsed space is waiting to be emitted

    def feed(self, chunk: str) -> str:
        """Add raw model text; return the cleaned text that can be shown now."""
        if self.done:
            return ""
        chunk = chunk.translate(self.DROP_CHARS)
        if not self._head_done:
            self._head += chunk
            if len(self._head) < self.HOLD_CHARS and ":" not in self._head:
                return ""
            chunk, self._head_done = self.PREFIX_RE.sub("", self._head, count=1), True
        return self._emit(chunk)

    def finish(self) -> str:
        """Flush held-back text when the stream ends."""
        if self._head_done or self.done:
            return ""
        self._head_done = True
        return self._emit(self.PREFIX_RE.sub("", self._head, count=1))

    def _emit(self, chunk: str) -> str:
        """Collapse whitespace and count sentence ends character by character."""
        out: List[str] = []
        for ch in chunk:
            if ch.isspace():
                if self._pending_end:            # ". " closes a sentence
                    self._pending_end = False
                    self.sentences += 1
                    if self.sentences >= self.max_sentences:
                        self.done = True
                        break
                if self.text or out:             # drop leading whitespace
                    self._space = True
                continue
            if self._space:
                out.append(" ")
                self._space = False
            out.append(ch)
            self._pending_end = ch in ".!?"
        emitted = "".join(out)
        self.text += emitted
        return emitted


def template_line(moment: KeyMoment, sport: str) -> str:
    """Rule-based fallback commentary used when the LLMs are unavailable."""
    if moment.actions:
        label = moment.actions[0][0]
    else:
        label = "the action" if sport.startswith("unknown") else f"the {sport} action"
    phrases = {
        1: f"A quieter spell here: {label}.",
        2: f"Steady play now: {label}.",
        3: f"The tempo is rising: {label}!",
        4: f"Big moment! {label}, real intensity now!",
        5: f"Incredible scenes! {label} at full speed, what a passage of play!",
    }
    return phrases[moment.excitement]


# --------------------------------------------------------------------------- #
# Engine
# --------------------------------------------------------------------------- #
class CommentaryEngine:
    """Combines the video model, both LLMs, sport label and feedback into commentary."""

    def __init__(self, analyst: Optional[SceneAnalyst], commentator: Optional[CommentatorLLM],
                 sport: str, feedback: FeedbackStore, mode: str = "highlights",
                 recognizer: Optional[ActionRecognizer] = None, max_sentences: int = 2):
        """Create the engine.

        Args:
            analyst: Vision LLM wrapper (``None`` disables scene description).
            commentator: Text LLM wrapper (``None`` forces template fallback).
            sport: Sport name (e.g. ``"football"``; empty -> ``"unknown sport"``).
            feedback: Stored user corrections.
            mode: ``"live"`` or ``"highlights"`` (selects the prompt style).
            recognizer: TimeSformer wrapper (``None`` = no action labels).
            max_sentences: Sentence limit enforced on the streamed output.
        """
        self.analyst = analyst
        self.commentator = commentator
        self.sport = (sport or "").strip() or "unknown sport"
        self.feedback = feedback
        self.mode = mode
        self.recognizer = recognizer
        self.max_sentences = max_sentences
        self.history: List[str] = []
        self.scene_history: List[str] = []
        self.last_frame: Optional[bytes] = None
        self.turn_history: List[Dict[str, str]] = []
        self.timings: Dict[str, List[float]] = {
            "action": [], "vision_llm": [], "text_llm": [], "first_token": []}
        self._lock = threading.Lock()  # history is also edited by user corrections
        self._warned = set()

    def _warn_once(self, key: str, message: str) -> None:
        """Log a warning only the first time ``key`` occurs."""
        if key not in self._warned:
            self._warned.add(key)
            log.warning(message)

    # ------------------------------------------------------------------ #
    def prepare(self, moment: KeyMoment, cancel: Optional[threading.Event] = None) -> None:
        """Understanding stage: TimeSformer labels + vision-LLM scene description.

        Results are cached on the moment (``moment.prepared``), so a highlight can
        be prepared ahead of playback and reused after a seek. If ``cancel`` is set
        while the vision LLM runs, the moment stays unprepared.
        """
        if moment.prepared:
            return
        if self.recognizer and self.recognizer.available and moment.frames_rgb:
            ts = time.time()
            moment.actions = self.recognizer.predict(moment.frames_rgb)
            self.timings["action"].append(time.time() - ts)
        scene = ""
        if self.analyst and moment.keyframes_jpeg:
            try:
                ts = time.time()
                # Pass only a high-confidence (>=65%) top TimeSformer label to the
                # vision model so compound/ambiguous labels never bias it.
                top_action = moment.actions[:1] if (moment.actions and moment.actions[0][1] >= 0.65) else []
                hint = top_action[0][0] if top_action else ""
                sport_hint = infer_sport(self.sport, moment.actions)
                sport = "" if sport_hint.startswith(("unknown", "sport shown")) else sport_hint
                with self._lock:
                    prev_scene = self.scene_history[-1] if self.scene_history else ""
                    # Only prepend the prior clip's ending frame in contiguous live
                    # mode; highlights are separate clips and must be described on
                    # their own frames so earlier plays do not bleed into later ones.
                    prev_frame = self.last_frame if self.mode == "live" else None
                scene = self.analyst.describe(moment.keyframes_jpeg, hint, moment.surface,
                                              sport, cancel, prev_scene=prev_scene,
                                              prev_frame=prev_frame)
                if cancel is not None and cancel.is_set():
                    return
                self.timings["vision_llm"].append(time.time() - ts)
                if scene:
                    with self._lock:
                        self.scene_history.append(scene)
                        self.last_frame = moment.keyframes_jpeg[-1]
                log.debug("t=%.1fs surface=%s actions=%s scene: %s", moment.peak_s,
                          moment.surface, hint or "-", scene)
            except LLMUnavailable as exc:
                self._warn_once("vision", f"Vision LLM unavailable ({exc}); "
                                          "continuing without scene descriptions.")
        moment.scene = scene
        moment.prepared = True

    def build_prompt(self, moment: KeyMoment) -> str:
        """Fill the commentator prompt template for a prepared moment."""
        with self._lock:
            has_prior = bool(self.history)
        # When the vision LLM produced a scene description, rely strictly on it
        # rather than injecting coarse Kinetics-400 labels (e.g. "catching or
        # throwing baseball") that can cause the text LLM to invent unseen plays.
        if moment.scene:
            action_line = ""
        else:
            fallback = moment.actions[0][0] if moment.actions else "unknown"
            action_line = f"PRIMARY ACTION: {fallback}\n"
        if has_prior:
            continuity = (
                "CONTINUATION: Pick up seamlessly from your last spoken line and "
                "narrate ONLY the new development in WHAT HAPPENED NEXT, using a "
                "fresh opening.\n"
            )
        else:
            continuity = ""
        active_sport = infer_sport(self.sport, moment.actions, moment.scene)
        return COMMENTATOR_USER.format(
            style=MODE_STYLE[self.mode],
            tone=EXCITEMENT_TONE.get(moment.excitement, EXCITEMENT_TONE[3]),
            clock=format_clock(moment.peak_s),
            sport=active_sport, surface=moment.surface or "unknown",
            action_line=action_line,
            scene=moment.scene or "not available",
            continuity=continuity,
            feedback=self.feedback.prompt_block())

    def comment(self, moment: KeyMoment, on_token: Optional[Callable[[str], None]] = None,
                cancel: Optional[threading.Event] = None) -> Optional[CommentaryLine]:
        """Produce commentary for one moment, streaming it token by token.

        Args:
            moment: The key moment (prepared here if needed).
            on_token: Called with every cleaned text piece as soon as it arrives.
            cancel: If set (pause / seek), generation stops immediately.

        Returns:
            The finished line (``interrupted=True`` if cancelled mid-way), or
            ``None`` if cancelled before any text was produced.
        """
        t0 = time.time()
        emit = on_token or (lambda _text: None)
        self.prepare(moment, cancel)
        if cancel is not None and cancel.is_set():
            return None
        cleaner = StreamCleaner(self.max_sentences)
        first_token: Optional[float] = None
        source = "llm"
        if self.commentator:
            ts = time.time()
            try:
                with self._lock:
                    # Keep the last 3 user/assistant turns for multi-turn continuity.
                    chat_hist = list(self.turn_history[-6:])
                prompt = self.build_prompt(moment)
                stream = self.commentator.stream(COMMENTATOR_SYSTEM, prompt,
                                                 cancel=cancel, history=chat_hist)
                try:
                    for piece in stream:
                        out = cleaner.feed(piece)
                        if out:
                            if first_token is None:
                                first_token = time.time() - ts
                            emit(out)
                        if cleaner.done:
                            break  # sentence limit reached: stop the model
                finally:
                    stream.close()  # closes the HTTP stream -> Ollama stops generating
                if not (cancel is not None and cancel.is_set()):
                    tail = cleaner.finish()
                    if tail:
                        first_token = time.time() - ts if first_token is None else first_token
                        emit(tail)
                self.timings["text_llm"].append(time.time() - ts)
                if first_token is not None:
                    self.timings["first_token"].append(first_token)
            except LLMUnavailable as exc:
                self._warn_once("text", f"Text LLM unavailable ({exc}); "
                                        "using template commentary.")
        text = cleaner.text.strip()
        interrupted = cancel is not None and cancel.is_set()
        if not text and not interrupted:
            text, source = template_line(moment, self.sport), "template"
            emit(text)
        if not text:
            return None
        if not interrupted:
            with self._lock:
                self.history.append(text)
                summary = f"[{format_clock(moment.peak_s)}] {moment.scene or actions_to_text(moment.actions)}"
                self.turn_history.append({"role": "user", "content": summary})
                self.turn_history.append({"role": "assistant", "content": text})
        return CommentaryLine(moment.peak_s, format_clock(moment.peak_s), text,
                              moment.excitement, moment.actions, moment.scene,
                              time.time() - t0, first_token, source, interrupted)

    def apply_correction(self, line: CommentaryLine, correction: str) -> None:
        """Store a user correction and use it in place of the original line."""
        with self._lock:
            self.feedback.add(line.text, correction, actions_to_text(line.actions))
            if line.text in self.history:
                self.history[self.history.index(line.text)] = correction
            line.text = correction
