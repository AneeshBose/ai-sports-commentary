# Sports Commentator from Video

Generates live or post-game commentary for sports footage using a video
transformer and two open-source LLMs. Commentary streams token by token and, in
the web dashboard, follows the video: it is produced while the video plays and
stops when you pause.

## How it works

1. **Moment detection** (OpenCV): frame-difference motion energy, ignoring
   camera cuts, picks the most active moments and sets an excitement level 1-5.
2. **Action recognition**: TimeSformer (`facebook/timesformer-base-finetuned-k400`)
   labels each clip with Kinetics-400 actions.
3. **LLM #1, vision** (default `gemma3:12b` via Ollama): describes the key-frames.
   The dominant frame colour is measured from pixels and passed in, so a blue
   turf is not mistaken for grass.
4. **LLM #2, text** (default `llama3.1:8b` via Ollama): writes the commentary from
   the scene, action labels, excitement, game clock/score and your corrections,
   streamed token by token.
5. Optional text-to-speech, user corrections (saved to `feedback.jsonl` and used
   as style examples), and latency / overlap metrics.

## Setup

Python 3.10+, a GPU is recommended for TimeSformer (falls back to CPU).

```bash
pip install -r requirements.txt
```

Install [Ollama](https://ollama.com), start it, and pull the models. These are the
defaults; adjust the names if you changed them in `main.py`:

```bash
ollama pull gemma3:12b
ollama pull llama3.1:8b
```

TimeSformer weights download from Hugging Face on first run. For spoken output on
Linux, also install `espeak-ng`. No API keys are needed.

## Usage

```bash
# Web dashboard (recommended): open http://localhost:8000
python main.py --ui

# Post-game highlights from a file
python main.py --video match.mp4 --mode highlights --sport football

# Live mode (file, webcam index or stream URL)
python main.py --video match.mp4 --mode live --sport football --realtime
```

In the dashboard, upload an H.264 MP4 or WebM, choose Live or Post-Game
Highlights, press Start, then press play on the video. Run `python main.py --help`
or see [`docs/execution.md`](docs/execution.md) for all options (match info JSON, TTS, reference
transcript scoring, feedback file, remote Ollama via `--ollama-host`).

## Repository layout

```
.
├── main.py                      entry point (calls commentator.cli)
├── requirements.txt
├── docs/execution.md            all run commands and options
└── commentator/
    ├── cli.py                   command-line modes (highlights, live, --ui)
    ├── video_analyzer.py        motion detection, highlights, TimeSformer, colour detection, playback reader
    ├── llm_clients.py           streaming Ollama client, scene analyst, commentator
    ├── commentary.py            prompts, match state, feedback store, commentary engine
    ├── speech.py                optional text-to-speech
    ├── evaluation.py            latency and text-overlap metrics
    └── web/
        ├── dashboard.py         web server with playback-synced streaming
        └── dashboard_ui.html    dashboard page
```

Run everything from the repository root (`python main.py ...`). The dashboard can
also be started with `python -m commentator.web.dashboard`.

## Limitations

- Motion energy cannot tell a goal from a camera pan; Kinetics labels are generic
  (no goals or fouls).
- Small LLMs can embellish despite prompt rules; players are not named unless you
  supply match info.
- Webcams and stream URLs cannot be paused, so commentary follows incoming frames.

## Acknowledgements

TimeSformer (Bertasius et al.), Gemma and Llama models, Ollama, Hugging Face
Transformers, OpenCV. Built as a university capstone project.
