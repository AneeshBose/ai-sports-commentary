#!/usr/bin/env python3
"""Sports Commentator from Video (Capstone_Project-CS[05]) - entry point.

Generates live or post-game commentary for a sports video using

* TimeSformer (video transformer)        -> action labels per clip,
* Gemma 3 vision LLM  (Ollama, LLM #1)   -> factual scene description,
* Llama 3.1 text LLM  (Ollama, LLM #2)   -> the commentary, streamed token by token,
* optional pyttsx3 TTS                   -> spoken commentary (WAV).

Three ways to run it:

* terminal, ``--mode highlights`` - post-game recap of the top moments;
* terminal, ``--mode live``       - window-by-window commentary of a file,
  webcam or stream;
* ``--ui``                        - web dashboard: commentary streams token by
  token in sync with the video and stops when it is paused (``dashboard.py``).

Run ``python main.py --help`` or see ``docs/execution.md`` for examples.
"""

import argparse
import logging
import os
import re
import sys
import threading
from typing import List, Optional

from commentator.commentary import CommentaryEngine, CommentaryLine, FeedbackStore, format_clock
from commentator.evaluation import mean, overlap_scores
from commentator.llm_clients import CommentatorLLM, OllamaClient, SceneAnalyst
from commentator.speech import SpeechSynthesizer
from commentator.video_analyzer import ActionRecognizer, KeyMoment, LiveGate, VideoAnalyzer

log = logging.getLogger("commentator")


def build_parser() -> argparse.ArgumentParser:
    """Define the command-line interface."""
    p = argparse.ArgumentParser(
        description="Generate live or post-game sports commentary from a video.")
    p.add_argument("--video", default=None,
                   help="video file, stream URL, or webcam index (not needed with --ui)")
    p.add_argument("--mode", choices=["highlights", "live"], default="highlights",
                   help="highlights = post-game recap of the top moments; "
                        "live = sequential window-by-window commentary")
    p.add_argument("--output", default="commentary_output.txt",
                   help="text file that receives '[clock] commentary' lines")
    p.add_argument("--sport", default="", help="sport name, e.g. football, cricket")
    # web dashboard
    p.add_argument("--ui", action="store_true",
                   help="start the web dashboard (choose the video in the page)")
    p.add_argument("--port", type=int, default=8000, help="dashboard port (with --ui)")
    p.add_argument("--host", default="127.0.0.1",
                   help="dashboard bind address (0.0.0.0 exposes it to the network)")
    # models
    p.add_argument("--vision-model", default="gemma3:12b",
                   help="Ollama vision-language model (LLM #1)")
    p.add_argument("--text-model", default="llama3.1:8b",
                   help="Ollama text model (LLM #2)")
    p.add_argument("--ollama-host", default=None,
                   help="Ollama URL (default: $OLLAMA_HOST or http://localhost:11434)")
    p.add_argument("--action-model", default=ActionRecognizer.DEFAULT_MODEL,
                   help="Hugging Face TimeSformer model id or local folder")
    p.add_argument("--no-action", action="store_true",
                   help="skip TimeSformer (motion + LLMs only)")
    # analysis
    p.add_argument("--max-highlights", type=int, default=8,
                   help="number of moments in highlights mode")
    p.add_argument("--min-gap", type=float, default=8.0,
                   help="minimum seconds between highlight moments")
    p.add_argument("--clip-seconds", type=float, default=6.0,
                   help="clip length analysed around each moment")
    p.add_argument("--window", type=float, default=6.0,
                   help="window length in live mode (seconds)")
    p.add_argument("--live-threshold", type=float, default=1.2,
                   help="live mode: comment when window energy >= threshold x baseline")
    p.add_argument("--realtime", action="store_true",
                   help="terminal live mode on a file: pace output to the video clock")
    p.add_argument("--max-seconds", type=float, default=None,
                   help="terminal live mode: stop after this much video time")
    # speech / feedback / evaluation
    p.add_argument("--tts", action="store_true",
                   help="also synthesise audio (WAV, terminal modes)")
    p.add_argument("--audio-output", default="commentary_audio.wav",
                   help="WAV file written when --tts is set")
    p.add_argument("--interactive", action="store_true",
                   help="terminal highlights mode: ask for a correction after each line")
    p.add_argument("--feedback-file", default="feedback.jsonl",
                   help="where user corrections are stored / loaded")
    p.add_argument("--reference", default=None,
                   help="optional human commentary text to compute overlap scores")
    p.add_argument("-v", "--verbose", action="store_true", help="debug logging")
    return p


class CommentatorApp:
    """Wires the analyzer, the two LLMs, TTS and feedback together and runs a mode."""

    def __init__(self, args: argparse.Namespace):
        """Build all components from the parsed arguments."""
        self.args = args
        self.analyzer = VideoAnalyzer(clip_seconds=args.clip_seconds)
        recognizer = None if args.no_action else ActionRecognizer(args.action_model)
        self.lines: List[CommentaryLine] = []
        self._lines_lock = threading.Lock()
        self.tts = SpeechSynthesizer() if args.tts else None

        analyst, commentator = self._build_llms()
        self.engine = CommentaryEngine(analyst, commentator, args.sport,
                                       FeedbackStore(args.feedback_file), args.mode,
                                       recognizer)

    # ------------------------------------------------------------------ #
    def _build_llms(self):
        """Create both LLM wrappers; a model that is not ready is disabled.

        Ready models are loaded into memory in background threads right away so
        the first commentary line is not delayed by model loading.
        """
        a = self.args
        vision = OllamaClient(a.vision_model, a.ollama_host, temperature=0.2)
        text = OllamaClient(a.text_model, a.ollama_host, temperature=0.35)
        analyst = commentator = None
        if vision.is_ready():
            analyst = SceneAnalyst(vision)
            threading.Thread(target=vision.warm_up, daemon=True).start()
        else:
            log.warning("Vision model '%s' not available at %s -> run "
                        "'ollama pull %s'. Continuing without scene descriptions.",
                        a.vision_model, vision.host, a.vision_model)
        if text.is_ready():
            commentator = CommentatorLLM(text)
            threading.Thread(target=text.warm_up, daemon=True).start()
        else:
            log.warning("Text model '%s' not available at %s -> run "
                        "'ollama pull %s'. Falling back to template commentary.",
                        a.text_model, text.host, a.text_model)
        return analyst, commentator

    # ------------------------------------------------------------------ #
    def record_line(self, line: CommentaryLine) -> None:
        """Remember a finished (or corrected) line and rewrite the transcript file."""
        with self._lines_lock:
            if not any(item is line for item in self.lines):  # identity, not equality
                self.lines.append(line)
            try:
                with open(self.args.output, "w", encoding="utf-8") as fh:
                    for item in self.lines:
                        cut = " ..." if item.interrupted else ""
                        fh.write(f"[{item.clock}] {item.text}{cut}\n")
            except OSError as exc:
                log.warning("Could not write %s: %s", self.args.output, exc)

    def _emit(self, moment: KeyMoment, interactive: bool = False) -> None:
        """Generate one line, streaming it to the terminal token by token."""
        started = False

        def print_token(text: str) -> None:
            """Print a streamed piece at once (the first one opens the line)."""
            nonlocal started
            if not started:
                started = True
                sys.stdout.write(f"[{format_clock(moment.peak_s)}] ")
            sys.stdout.write(text)
            sys.stdout.flush()

        line = self.engine.comment(moment, on_token=print_token)
        if started:
            print(flush=True)
        if line is None:
            return
        if interactive and sys.stdin.isatty():
            fix = input("  correction (Enter = accept): ").strip()
            if fix:
                self.engine.apply_correction(line, fix)
        self.record_line(line)
        if self.tts:
            self.tts.add_line(line.time_s, line.text, line.excitement)

    # ------------------------------------------------------------------ #
    def run(self) -> int:
        """Run the selected mode, then print the summary. Returns an exit code."""
        a = self.args
        try:
            if a.mode == "highlights":
                self._run_highlights()
            else:
                self._run_live()
        except OSError as exc:  # unreadable video, unwritable output, ...
            log.error("%s", exc)
            return 2
        except KeyboardInterrupt:
            log.warning("Interrupted - writing what has been produced so far.")
        self._finish()
        return 0

    def _run_highlights(self) -> None:
        """Post-game mode: find the top moments, then comment them in time order."""
        a = self.args
        log.info("Scanning video for key moments ...")
        moments, duration = self.analyzer.find_highlights(a.video, a.max_highlights,
                                                          a.min_gap)
        log.info("Found %d key moments in %.0fs of video", len(moments), duration)
        for m in moments:
            self._emit(m, interactive=a.interactive)

    def _run_live(self) -> None:
        """Terminal live mode: comment consecutive windows as they are read.

        ``LiveGate`` comments a window when its motion energy is at least
        ``--live-threshold`` times the running baseline, after two silent windows,
        or when it is the first window.
        """
        a = self.args
        if a.interactive:
            log.warning("--interactive is only used in highlights mode; "
                        "corrections from --feedback-file are still applied.")
        gate = LiveGate(a.live_threshold)
        for moment in self.analyzer.iter_live_windows(a.video, a.window, a.realtime,
                                                      a.max_seconds):
            if gate.should_comment(moment):
                self._emit(moment)

    # ------------------------------------------------------------------ #
    def _finish(self) -> None:
        """Save audio, print latency statistics and optional overlap scores."""
        a = self.args
        if self.tts:
            dur = self.tts.save(a.audio_output)
            if dur is not None:
                print(f"\nAudio written to {a.audio_output} ({dur:.1f}s)")
        t = self.engine.timings
        print("\n--- summary ---")
        print(f"lines: {len(self.lines)}  "
              f"(template fallback: {sum(l.source == 'template' for l in self.lines)}, "
              f"interrupted: {sum(l.interrupted for l in self.lines)})")
        print(f"mean latency/line: {mean([l.latency_s for l in self.lines]):.2f}s  "
              f"TimeSformer: {mean(t['action']):.2f}s  "
              f"vision LLM: {mean(t['vision_llm']):.2f}s  "
              f"text LLM: {mean(t['text_llm']):.2f}s  "
              f"first token: {mean(t['first_token']):.2f}s")
        print(f"commentary saved to {a.output}")
        if a.reference and self.lines:
            self._report_overlap(a.reference)

    def _report_overlap(self, ref_path: str) -> None:
        """Print lexical overlap between the output and a reference transcript."""
        try:
            with open(ref_path, "r", encoding="utf-8") as fh:
                ref = re.sub(r"\[[^\]]*\]", " ", fh.read())  # drop [mm:ss] tags
        except OSError as exc:
            log.warning("Cannot read reference file: %s", exc)
            return
        scores = overlap_scores(" ".join(l.text for l in self.lines), ref)
        print("overlap vs reference: " +
              "  ".join(f"{k}={v:.3f}" for k, v in scores.items()))


def main(argv: Optional[List[str]] = None) -> int:
    """Parse arguments, validate the video source and run the application."""
    args = build_parser().parse_args(argv)
    logging.basicConfig(level=logging.DEBUG if args.verbose else logging.INFO,
                        format="%(levelname)s %(name)s: %(message)s")
    if args.ui:  # the video is chosen (uploaded / typed) in the dashboard page
        from commentator.web.dashboard import serve
        tuning = {
            "max_highlights": args.max_highlights,
            "min_gap": args.min_gap,
            "clip_seconds": args.clip_seconds,
            "window": args.window,
            "live_threshold": args.live_threshold,
            "max_seconds": args.max_seconds,
            "realtime": args.realtime,
        }
        try:
            serve(args.host, args.port, args.feedback_file, args.ollama_host, tuning=tuning)
        except OSError as exc:  # e.g. port already in use
            log.error("Cannot start the dashboard: %s", exc)
            return 2
        return 0
    if not args.video:
        log.error("--video is required (or use --ui to choose it in the browser).")
        return 2
    is_local_file = not str(args.video).isdigit() and "://" not in args.video
    if is_local_file and not os.path.exists(args.video):
        log.error("Video file not found: %s", args.video)
        return 2
    return CommentatorApp(args).run()


if __name__ == "__main__":
    sys.exit(main())
