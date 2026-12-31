"""Video analysis for the Sports Commentator project (CS05).

This module turns raw sports footage into *key moments*:

1. ``MotionDetector``   - cheap frame-difference "motion energy" signal used to
                          find the most active parts of a video.
2. ``select_peaks``     - picks the top-K well separated peaks of that signal.
3. ``dominant_colour``  - names the main colour of a frame (usually the playing
                          surface) so the LLMs do not assume a green grass pitch.
4. ``ActionRecognizer`` - TimeSformer (video transformer, Kinetics-400) that
                          labels what is happening in an 8-frame clip.
5. ``VideoAnalyzer``    - highlight detection (whole file) and sequential live
                          windows (file, webcam or stream).
6. ``PlaybackReader``   - decodes a file only up to the current playback
                          position; used by the synchronised player.
7. ``LiveGate``         - decides which live windows deserve commentary.

Only ``opencv-python`` and ``numpy`` are needed for the motion pipeline.
``torch`` / ``transformers`` are imported lazily so that the program still runs
(without action labels) when they are missing.
"""

import logging
import time
from dataclasses import dataclass, field
from typing import Iterator, List, Optional, Sequence, Tuple

import cv2
import numpy as np

log = logging.getLogger("commentator.video")

# Size of the grayscale thumbnails used for the motion signal (small = fast).
MOTION_THUMB_SIZE = (160, 90)
# Longest side (pixels) of key-frames sent to the vision LLM (matches Gemma 3's
# 896px vision encoder so small subjects in wide/vertical shots stay legible).
KEYFRAME_MAX_SIDE = 896


# --------------------------------------------------------------------------- #
# Data containers
# --------------------------------------------------------------------------- #
@dataclass
class KeyMoment:
    """A short, interesting segment of the video.

    Attributes:
        start_s: Start of the clip (seconds of video time).
        end_s: End of the clip (seconds of video time).
        peak_s: Time of the strongest motion inside the clip.
        score: Raw motion-energy score at the peak.
        excitement: Discrete excitement level 1 (calm) .. 5 (very intense).
        frames_rgb: Frames (RGB, uint8) sampled evenly over the clip, used by
            the action recognizer.
        keyframes_jpeg: JPEG bytes of a few frames, used by the vision LLM.
        actions: Action labels predicted by TimeSformer as ``(label, prob)``.
        surface: Dominant colour measured from the pixels, e.g.
            ``"blue (61% of the frame)"`` (usually the playing surface).
        scene: Vision-LLM description (filled by ``CommentaryEngine.prepare``).
        prepared: True once ``actions`` and ``scene`` have been computed; lets the
            player prepare highlights ahead of playback and reuse them.
    """

    start_s: float
    end_s: float
    peak_s: float
    score: float
    excitement: int = 1
    frames_rgb: List[np.ndarray] = field(default_factory=list, repr=False)
    keyframes_jpeg: List[bytes] = field(default_factory=list, repr=False)
    actions: List[Tuple[str, float]] = field(default_factory=list)
    surface: str = ""
    scene: str = ""
    prepared: bool = False


# --------------------------------------------------------------------------- #
# Pure helper functions (easy to unit-test)
# --------------------------------------------------------------------------- #
# Minimum reference energy (gray levels) so near-static footage does not make
# every tiny flicker look "exciting".
MIN_REFERENCE_ENERGY = 0.5
# Upper ratio bounds for excitement levels 1..4 (anything above -> level 5).
EXCITEMENT_BOUNDS = (1.3, 1.8, 2.5, 3.5)


def excitement_level(ratio: float) -> int:
    """Map ``ratio`` = (moment energy / typical energy) to an excitement level 1..5.

    "Typical" is the median energy of the whole video (highlights mode) or the
    running average of previous windows (live mode). A ratio around 1 means normal
    play (level 1); 3.5x or more is level 5.
    """
    for level, bound in enumerate(EXCITEMENT_BOUNDS, start=1):
        if ratio < bound:
            return level
    return 5


def select_peaks(times: Sequence[float], scores: Sequence[float], k: int,
                 min_gap_s: float) -> List[int]:
    """Greedy non-maximum-suppression peak picking.

    Candidates are local maxima of ``scores``. They are visited from the highest
    score downwards and accepted only if they are at least ``min_gap_s`` seconds
    away from every already accepted peak.

    Returns:
        Indices (into ``times``) of the accepted peaks sorted in time order.
    """
    n = len(scores)
    if n == 0 or k <= 0:
        return []
    s = np.asarray(scores, dtype=float)
    # Local maxima (plateaus count once thanks to the >= / > asymmetry).
    candidates = [i for i in range(n)
                  if s[i] > 0
                  and (i == 0 or s[i] >= s[i - 1])
                  and (i == n - 1 or s[i] > s[i + 1])]
    candidates.sort(key=lambda i: s[i], reverse=True)
    chosen: List[int] = []
    for i in candidates:
        if all(abs(times[i] - times[j]) >= min_gap_s for j in chosen):
            chosen.append(i)
            if len(chosen) == k:
                break
    return sorted(chosen)


def smooth(signal: Sequence[float], width: int) -> np.ndarray:
    """Moving-average smoothing with edge padding (``width`` samples)."""
    x = np.asarray(signal, dtype=float)
    if width <= 1 or len(x) == 0:
        return x
    pad = width // 2
    padded = np.pad(x, (pad, width - 1 - pad), mode="edge")
    return np.convolve(padded, np.ones(width) / width, mode="valid")


def shrink_frame(frame: np.ndarray, max_side: int = KEYFRAME_MAX_SIDE) -> np.ndarray:
    """Downscale a frame so its longest side is at most ``max_side`` pixels."""
    h, w = frame.shape[:2]
    scale = max_side / float(max(h, w))
    if scale >= 1.0:
        return frame
    return cv2.resize(frame, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)


def encode_jpeg(frame_rgb: np.ndarray, max_side: int = KEYFRAME_MAX_SIDE) -> bytes:
    """Downscale an RGB frame so its longest side is ``max_side`` and JPEG-encode it."""
    ok, buf = cv2.imencode(".jpg", cv2.cvtColor(shrink_frame(frame_rgb, max_side),
                                                cv2.COLOR_RGB2BGR),
                           [cv2.IMWRITE_JPEG_QUALITY, 85])
    if not ok:
        raise RuntimeError("JPEG encoding failed")
    return buf.tobytes()


# Upper OpenCV hue bound (hue range is 0..179) of each colour name.
_HUE_BINS = ((8, "red"), (20, "orange"), (33, "yellow"), (78, "green"),
             (95, "teal"), (130, "blue"), (150, "purple"), (170, "pink"), (180, "red"))


def dominant_colour(frame_rgb: np.ndarray) -> Tuple[str, float]:
    """Name the most common colour in the lower third of a frame and its pixel share.

    Sampling only the bottom third focuses on the playing surface (pitch, court,
    or turf) rather than stadium stands, crowds, or sky in the upper frame. The
    crop is shrunk to 64x18 and converted to HSV; each pixel votes for a colour
    name (dark orange/red counts as brown; unsaturated pixels vote white/grey/black).

    Returns:
        ``(colour_name, fraction_of_pixels)``.
    """
    h_px = frame_rgb.shape[0]
    lower = frame_rgb[int(h_px * 2 // 3):, :] if h_px >= 3 else frame_rgb
    small = cv2.resize(lower, (64, 18), interpolation=cv2.INTER_AREA)
    hsv = cv2.cvtColor(small, cv2.COLOR_RGB2HSV).reshape(-1, 3).astype(np.int32)
    h, s, v = hsv[:, 0], hsv[:, 1], hsv[:, 2]
    bounds = np.array([b for b, _ in _HUE_BINS])
    hue_names = np.array([n for _, n in _HUE_BINS])
    names = hue_names[np.searchsorted(bounds, h, side="right").clip(0, len(bounds) - 1)]
    names = np.where((h >= 5) & (h < 20) & (v < 150), "brown", names)
    names = np.where(s < 60, np.where(v >= 180, "white", "grey"), names)
    names = np.where(v < 50, "black", names)
    values, counts = np.unique(names, return_counts=True)
    best = int(np.argmax(counts))
    return str(values[best]), float(counts[best]) / len(names)


def describe_colour(frame_rgb: np.ndarray) -> str:
    """Human-readable dominant lower-frame colour, e.g. ``"green (64% of lower frame)"``."""
    name, share = dominant_colour(frame_rgb)
    return f"{name} ({share:.0%} of lower frame)"


# --------------------------------------------------------------------------- #
# Motion detector
# --------------------------------------------------------------------------- #
class MotionDetector:
    """Computes a per-frame "motion energy" from consecutive frames.

    Energy is the mean absolute difference of small grayscale thumbnails. Broadcast
    footage contains hard camera *cuts* (replays, close-ups) that change almost
    every pixel; these are not play action, so frames where more than
    ``cut_fraction`` of the pixels changed strongly are reported as 0 energy.
    """

    def __init__(self, cut_fraction: float = 0.85, pixel_threshold: int = 25):
        """Create a detector.

        Args:
            cut_fraction: Fraction of changed pixels above which a frame pair is
                treated as a scene cut (energy forced to 0).
            pixel_threshold: Gray-level difference that counts as "changed".
        """
        self.cut_fraction = cut_fraction
        self.pixel_threshold = pixel_threshold
        self._prev: Optional[np.ndarray] = None

    def reset(self) -> None:
        """Forget the previous frame (call when starting a new clip)."""
        self._prev = None

    def update(self, frame_bgr: np.ndarray) -> float:
        """Feed the next frame (BGR) and return its motion energy (0 for the first)."""
        gray = cv2.cvtColor(cv2.resize(frame_bgr, MOTION_THUMB_SIZE,
                                       interpolation=cv2.INTER_AREA),
                            cv2.COLOR_BGR2GRAY)
        gray = cv2.GaussianBlur(gray, (5, 5), 0).astype(np.int16)
        if self._prev is None:
            self._prev = gray
            return 0.0
        diff = np.abs(gray - self._prev)
        self._prev = gray
        if float((diff > self.pixel_threshold).mean()) > self.cut_fraction:
            return 0.0  # scene cut, not action
        return float(diff.mean())


# --------------------------------------------------------------------------- #
# TimeSformer action recognizer
# --------------------------------------------------------------------------- #
class ActionRecognizer:
    """Wraps a Hugging Face TimeSformer video-classification model.

    TimeSformer (divided space-time attention) is fine-tuned on Kinetics-400,
    whose classes include many sports ("dribbling basketball", "playing cricket",
    "kicking soccer ball", ...). It labels an 8-frame clip.

    If ``torch`` / ``transformers`` / the weights are unavailable the recognizer
    marks itself unavailable and ``predict`` returns ``[]`` so the rest of the
    pipeline keeps working (action labels are simply missing from the prompt).
    """

    DEFAULT_MODEL = "facebook/timesformer-base-finetuned-k400"

    def __init__(self, model_name: str = DEFAULT_MODEL, device: Optional[str] = None,
                 model=None, processor=None):
        """Load the model.

        Args:
            model_name: Hugging Face model id or a local folder with the weights.
            device: ``"cuda"`` / ``"cpu"``; auto-detected when ``None``.
            model: Optional pre-built model (dependency injection for tests).
            processor: Optional pre-built image processor (for tests).
        """
        self.model_name = model_name
        self.available = False
        self.num_frames = 8
        self._torch = None
        try:
            import torch
            self._torch = torch
            if model is None or processor is None:
                from transformers import (AutoImageProcessor,
                                          TimesformerForVideoClassification)
                try:  # use the local cache first, download only if needed
                    processor = AutoImageProcessor.from_pretrained(
                        model_name, local_files_only=True)
                    model = TimesformerForVideoClassification.from_pretrained(
                        model_name, local_files_only=True)
                except OSError:
                    processor = AutoImageProcessor.from_pretrained(model_name)
                    model = TimesformerForVideoClassification.from_pretrained(model_name)
            self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
            self.model = model.to(self.device).eval()
            if self.device == "cuda":
                self.model = self.model.half()  # fp16 is plenty for inference
            self.processor = processor
            self.num_frames = int(getattr(self.model.config, "num_frames", 8))
            self.available = True
            log.info("TimeSformer ready (%s on %s)", model_name, self.device)
        except Exception as exc:  # missing package, no network, no weights ...
            log.warning("TimeSformer unavailable (%s: %s) - continuing without "
                        "action labels.", type(exc).__name__, exc)

    def predict(self, frames_rgb: Sequence[np.ndarray], top_k: int = 3
                ) -> List[Tuple[str, float]]:
        """Classify a clip.

        Args:
            frames_rgb: ``num_frames`` RGB frames (HxWx3, uint8).
            top_k: Number of labels to return.

        Returns:
            ``[(label, probability), ...]`` sorted by probability (may be empty).
        """
        if not self.available or len(frames_rgb) < self.num_frames:
            return []
        torch = self._torch
        try:
            inputs = self.processor(list(frames_rgb[:self.num_frames]),
                                    return_tensors="pt")
            pixel_values = inputs["pixel_values"].to(self.device)
            if self.device == "cuda":
                pixel_values = pixel_values.half()
            with torch.no_grad():
                logits = self.model(pixel_values=pixel_values).logits[0]
            probs = torch.softmax(logits.float(), dim=-1)
            top = torch.topk(probs, k=min(top_k, probs.numel()))
            id2label = self.model.config.id2label
            return [(str(id2label[int(i)]), float(p))
                    for p, i in zip(top.values.tolist(), top.indices.tolist())]
        except Exception as exc:
            log.warning("TimeSformer inference failed: %s", exc)
            return []


# --------------------------------------------------------------------------- #
# Video analyzer
# --------------------------------------------------------------------------- #
def capture_fps(cap: cv2.VideoCapture) -> float:
    """Frame rate reported by a capture, or 25 when it is missing / implausible."""
    fps = cap.get(cv2.CAP_PROP_FPS) or 0.0
    return fps if 1.0 <= fps <= 120.0 else 25.0


class VideoAnalyzer:
    """Finds key moments and extracts the frames needed for commentary.

    Usage patterns:

    * ``find_highlights``   - post-game: scans the whole file, returns the top-K
      moments in temporal order.
    * ``iter_live_windows`` - live (CLI): yields consecutive windows from a file,
      webcam index or stream URL as they are read.
    * ``window_moment``     - builds a moment from frames sampled in one window
      (shared by ``iter_live_windows`` and ``PlaybackReader``).
    """

    def __init__(self, sample_fps: float = 4.0, clip_seconds: float = 6.0,
                 num_keyframes: int = 4, num_clip_frames: int = 8):
        """Create an analyzer.

        Args:
            sample_fps: Frames per second used for the motion signal.
            clip_seconds: Length of the clip extracted around each moment.
            num_keyframes: Frames per moment passed to the vision LLM.
            num_clip_frames: Frames per moment passed to TimeSformer.
        """
        self.sample_fps = sample_fps
        self.clip_seconds = clip_seconds
        self.num_keyframes = num_keyframes
        self.num_clip_frames = num_clip_frames

    # ------------------------------------------------------------------ #
    @staticmethod
    def open_capture(source: str) -> cv2.VideoCapture:
        """Open a file path, stream URL, or camera index (e.g. ``"0"``)."""
        cap = cv2.VideoCapture(int(source) if str(source).isdigit() else source)
        if not cap.isOpened():
            raise IOError(f"Cannot open video source: {source}")
        return cap

    # ------------------------------------------------------------------ #
    def find_highlights(self, source: str, max_moments: int = 8,
                        min_gap_s: float = 8.0) -> Tuple[List[KeyMoment], float]:
        """Scan a whole video file and return its most active moments.

        Pass 1 computes the motion-energy signal at ``sample_fps``; pass 2 seeks
        to each selected peak and extracts the clip frames.

        Returns:
            ``(moments, duration_seconds)``; moments are sorted by time.
        """
        cap = self.open_capture(source)
        fps = capture_fps(cap)
        step = max(1, int(round(fps / self.sample_fps)))
        detector = MotionDetector()
        times: List[float] = []
        energy: List[float] = []
        idx = 0
        while True:
            if not cap.grab():
                break
            if idx % step == 0:
                ok, frame = cap.retrieve()
                if ok:
                    times.append(idx / fps)
                    energy.append(detector.update(frame))
            idx += 1
        duration = idx / fps
        log.info("Scanned %.1fs of video (%d samples)", duration, len(times))
        # Pass 1 consumed the stream to EOF; reopen so pass-2 seeks are reliable.
        cap.release()
        cap = self.open_capture(source)

        sig = smooth(energy, max(1, int(round(self.sample_fps))))  # ~1 s window
        # Exclude the dead tail of the video so we never pick a highlight on the
        # final frame with no playback time left to speak about it.
        tail_margin = min(4.0, duration * 0.20) if duration > 6.0 else 0.0
        peak_sig = sig.copy()
        if tail_margin > 0:
            for idx_t, t_val in enumerate(times):
                if t_val > duration - tail_margin:
                    peak_sig[idx_t] = 0.0
        peaks = select_peaks(times, peak_sig, max_moments, min_gap_s)
        # "Typical" activity = median of the smoothed signal.
        reference = max(float(np.median(sig)) if len(sig) else 0.0,
                        MIN_REFERENCE_ENERGY)

        moments: List[KeyMoment] = []
        for p in peaks:
            peak_t = times[p]
            start = max(0.0, peak_t - self.clip_seconds / 2)
            end = min(duration, start + self.clip_seconds)
            m = KeyMoment(start, end, peak_t, float(sig[p]),
                          excitement_level(float(sig[p]) / reference))
            self._fill_clip(cap, fps, m)
            moments.append(m)
        cap.release()
        return moments, duration

    # ------------------------------------------------------------------ #
    def _fill_clip(self, cap: cv2.VideoCapture, fps: float, m: KeyMoment) -> None:
        """Seek to ``m.start_s`` and fill ``frames_rgb`` / ``keyframes_jpeg``."""
        n_total = max(self.num_clip_frames, 2)
        target_times = np.linspace(m.start_s, max(m.start_s, m.end_s - 1 / fps), n_total)
        frames: List[np.ndarray] = []
        for t in target_times:
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(round(t * fps)))
            ok, bgr = cap.read()
            if ok:
                frames.append(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
        self._attach_frames(m, frames)

    def _attach_frames(self, m: KeyMoment, frames: List[np.ndarray]) -> None:
        """Store clip frames, derive the JPEG key-frames and measure the surface colour."""
        if not frames:
            return
        # Pad by repeating the last frame so TimeSformer always gets 8 frames.
        while len(frames) < self.num_clip_frames:
            frames.append(frames[-1])
        m.frames_rgb = frames
        picks = np.linspace(0, len(frames) - 1, self.num_keyframes).round().astype(int)
        m.keyframes_jpeg = [encode_jpeg(frames[i]) for i in sorted(set(picks))]
        m.surface = describe_colour(frames[len(frames) // 2])

    def window_moment(self, frames_bgr: Sequence[np.ndarray], times: Sequence[float],
                      start_s: float, end_s: float) -> Optional[KeyMoment]:
        """Build a ``KeyMoment`` from the frames sampled inside one window.

        The motion signal of the window locates its peak; evenly spaced frames
        become the TimeSformer clip and the vision-LLM key-frames. Returns
        ``None`` if fewer than two frames are available. ``excitement`` is left
        at 1 - live callers set it with :class:`LiveGate`.
        """
        if len(frames_bgr) < 2:
            return None
        detector = MotionDetector()
        energies = [detector.update(f) for f in frames_bgr]
        sig = smooth(energies, max(1, int(round(self.sample_fps))))
        peak_i = int(np.argmax(sig))
        m = KeyMoment(start_s, end_s, times[peak_i], float(sig[peak_i]))
        pick = np.linspace(0, len(frames_bgr) - 1, self.num_clip_frames).round().astype(int)
        self._attach_frames(m, [cv2.cvtColor(frames_bgr[i], cv2.COLOR_BGR2RGB) for i in pick])
        return m

    # ------------------------------------------------------------------ #
    def iter_live_windows(self, source: str, window_s: float = 6.0,
                          realtime: bool = False,
                          stop_after_s: Optional[float] = None) -> Iterator[KeyMoment]:
        """Yield one ``KeyMoment`` per consecutive window of a source (CLI live mode).

        The source (file, webcam or URL) is read sequentially.

        Args:
            source: File path, stream URL or camera index.
            window_s: Window length in seconds.
            realtime: If True and the source is a file, pace the loop so that
                windows are delivered no faster than video time.
            stop_after_s: Optional cap on the processed duration.
        """
        cap = self.open_capture(source)
        fps = capture_fps(cap)
        step = max(1, int(round(fps / self.sample_fps)))
        per_window = int(round(window_s * fps))
        wall_start = time.time()
        idx = 0
        try:
            while True:
                sampled: List[np.ndarray] = []   # BGR frames kept for the clip
                sample_times: List[float] = []
                w_start = idx / fps
                eof = False
                for _ in range(per_window):
                    if not cap.grab():
                        eof = True
                        break
                    if idx % step == 0:
                        ok, frame = cap.retrieve()
                        if ok:
                            sampled.append(shrink_frame(frame))
                            sample_times.append(idx / fps)
                    idx += 1
                m = self.window_moment(sampled, sample_times, w_start, idx / fps)
                if m is None:
                    break
                if realtime and not str(source).isdigit():
                    delay = idx / fps - (time.time() - wall_start)
                    if delay > 0:
                        time.sleep(delay)
                yield m
                if eof or (stop_after_s is not None and idx / fps >= stop_after_s):
                    break
        finally:
            cap.release()


# --------------------------------------------------------------------------- #
# Synchronised playback support
# --------------------------------------------------------------------------- #
class PlaybackReader:
    """Decodes a seekable video file sequentially, but only up to the playback position.

    Used by the synchronised player: frames are read *as they are played*, so the
    live analysis never looks ahead of what the viewer has seen, and the decoding
    cost is spread over the window instead of being paid when it ends. Frames are
    sampled at the analyzer's ``sample_fps`` and kept downscaled (640 px).
    """

    def __init__(self, analyzer: VideoAnalyzer, path: str):
        """Open ``path`` (raises ``IOError`` if OpenCV cannot read it)."""
        self.analyzer = analyzer
        self.cap = analyzer.open_capture(path)
        self.fps = capture_fps(self.cap)
        frames = int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        self.duration = frames / self.fps if frames > 0 else float("inf")
        self.step = max(1, int(round(self.fps / analyzer.sample_fps)))
        self.at_end = False
        self._next = 0                                     # next frame index to decode
        self._samples: List[Tuple[float, np.ndarray]] = []  # (time, BGR frame)

    def seek(self, t: float) -> None:
        """Jump to video time ``t`` and forget buffered frames."""
        idx = max(0, int(round(t * self.fps)))
        self.cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        self._next = idx
        self._samples.clear()
        self.at_end = False

    def advance_to(self, t: float) -> None:
        """Decode frames up to video time ``t`` (sets ``at_end`` at end of file)."""
        target = int(t * self.fps)
        while self._next < target and not self.at_end:
            if not self.cap.grab():
                self.at_end = True
                self.duration = min(self.duration, self._next / self.fps)
                break
            if self._next % self.step == 0:
                ok, frame = self.cap.retrieve()
                if ok:
                    self._samples.append((self._next / self.fps, shrink_frame(frame)))
            self._next += 1

    def window(self, start_s: float, end_s: float) -> Optional[KeyMoment]:
        """Turn the decoded frames of ``[start_s, end_s)`` into a ``KeyMoment``."""
        chosen = [(t, f) for t, f in self._samples if start_s <= t < end_s]
        self._samples = [(t, f) for t, f in self._samples if t >= end_s]
        return self.analyzer.window_moment([f for _, f in chosen], [t for t, _ in chosen],
                                           start_s, min(end_s, self.duration))

    def release(self) -> None:
        """Close the underlying capture."""
        self.cap.release()


class LiveGate:
    """Decides which live windows get commentary (shared by CLI live mode and the player).

    Each window's peak energy is compared with a running baseline (exponential
    moving average of earlier window peaks, weight ``alpha``); the ratio sets the
    excitement level. A window is commented when the ratio is at least
    ``threshold`` or after ``max_quiet`` silent windows in a row, so the
    commentary never goes quiet for long. The first window (and the first after a
    ``reset_quiet``) is always commented.
    """

    def __init__(self, threshold: float = 1.2, max_quiet: int = 2, alpha: float = 0.3):
        """Create a gate with the given threshold, silence limit and EMA weight."""
        self.threshold = threshold
        self.max_quiet = max_quiet
        self.alpha = alpha
        self.baseline: Optional[float] = None
        self.quiet = max_quiet

    def should_comment(self, moment: KeyMoment) -> bool:
        """Set ``moment.excitement``, update the baseline and return the decision."""
        prior = max(self.baseline if self.baseline is not None else moment.score,
                    MIN_REFERENCE_ENERGY)
        ratio = moment.score / prior
        moment.excitement = excitement_level(ratio)
        self.baseline = (moment.score if self.baseline is None
                         else (1 - self.alpha) * self.baseline + self.alpha * moment.score)
        if ratio >= self.threshold or self.quiet >= self.max_quiet:
            self.quiet = 0
            return True
        self.quiet += 1
        return False

    def reset_quiet(self) -> None:
        """Force commentary on the next window (used after play / seek)."""
        self.quiet = self.max_quiet
