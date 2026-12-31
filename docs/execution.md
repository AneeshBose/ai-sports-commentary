Sports Commentator from Video (Capstone_Project-CS[05])
Run everything from inside the Codebase folder (all files are in one directory).
No API key is needed: both LLMs run locally through Ollama.

------------------------------------------------------------------
1. ONE-TIME SETUP
------------------------------------------------------------------
Python 3.10+ is required.

    pip install -r requirements.txt

GPU note: TimeSformer uses the GPU automatically (fp16) and falls back to CPU if
CUDA is unavailable. If torch warns that your NVIDIA driver is too old, install a
torch build that matches your driver, e.g. `pip install torch==2.6.0` (CUDA 12.4).

Install Ollama (https://ollama.com) and pull the two LLMs, then make sure the
server is running (`ollama serve`, or the desktop app):

    ollama pull gemma3:12b       # LLM #1: vision-language model (scene description)
    ollama pull llama3.1:8b      # LLM #2: text model (commentary writer)

The TimeSformer weights (facebook/timesformer-base-finetuned-k400) are downloaded
automatically from Hugging Face on first run.

Optional, only for --tts on Linux:   sudo apt-get install espeak-ng

------------------------------------------------------------------
2. COMMANDS
------------------------------------------------------------------
Input : --video <file | stream URL | webcam index>
Output: "[mm:ss] commentary" lines on screen and in --output (default
        commentary_output.txt); optional WAV (--tts); a run summary.

A) Post-game highlight commentary (default mode):

    python main.py --video match.mp4 --mode highlights --sport football

B) Live mode (window-by-window; use --realtime to pace a file to the video clock):

    python main.py --video match.mp4 --mode live --sport football --realtime
    python main.py --video 0 --mode live --sport football          (webcam)
    python main.py --video rtsp://host/stream --mode live          (stream URL)

C) With spoken audio (WAV) and a reference transcript for the overlap metrics:

    python main.py --video match.mp4 --mode highlights --sport football --tts --audio-output commentary_audio.wav --reference reference.txt

D) Interactive user feedback (highlights mode). After each line you can type a
   better version; it is saved to feedback.jsonl and used as a style example in
   all later runs:

    python main.py --video match.mp4 --mode highlights --interactive

E) Web dashboard (synchronized video, text & audio commentary, Live vs Highlights
   mode switcher, token streaming, and interactive user feedback loop):

    python main.py --ui --host 0.0.0.0 --port 8000
    (or directly: python dashboard.py --host 0.0.0.0 --port 8000)

   Then open http://localhost:8000 in a browser. Upload a video (H.264 MP4 or
   WebM play in all browsers), choose Live or Post-Game Highlights, press Start,
   wait for the backend Ready state, then press Play.

F) Other useful options:

    --max-highlights 8   --min-gap 8   --clip-seconds 6     (highlights mode)
    --window 6  --live-threshold 1.2  --max-seconds 120      (live mode)
    --vision-model gemma3:12b  --text-model llama3.1:8b      (any Ollama models)
    --ollama-host http://host:11434   (or set the OLLAMA_HOST environment variable)
    --no-action          skip TimeSformer (motion + LLMs only)
    -v                   debug logging

A remote Ollama server that needs a token can be used by setting the environment
variable OLLAMA_API_KEY (it is never stored in the code or in any file).

Run `python main.py --help` for the complete list.
