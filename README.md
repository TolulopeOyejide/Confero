# Confero — AI Meeting Companion

Record a conversation live in the browser, or upload an existing audio/video
file, and Confero transcribes it and pulls out the key points. Built on top
of the same Whisper transcription approach as the STT lab, swapped from a
Gradio UI to a custom HTML/CSS/JS frontend talking to a small Flask API.

```
confero/
├── frontend/
│   └── index.html        # the whole UI — open directly in a browser
└── backend/
    ├── app.py             # Flask API: /transcribe and /summarize
    └── requirements.txt
```

## 1. Set up the backend

```bash
cd backend
python3 -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

Install ffmpeg (used to normalize any uploaded audio/video into a format
Whisper can read):

```bash
# macOS
brew install ffmpeg

# Ubuntu / Debian
sudo apt update && sudo apt install ffmpeg -y
```

Run the server:

```bash
python3 app.py
```

The first request will take a little while — it downloads the Whisper model
(`openai/whisper-base` by default) and, if you're not using OpenAI, the
summarization model too. After that they're cached locally and load fast.

By default the server listens on `http://localhost:5000`.

## 2. Open the frontend

Just open `frontend/index.html` in your browser — no build step. Click the
"Backend" toggle at the top right if your server runs somewhere other than
`http://localhost:5000`.

Two ways to get audio in:
- **Record** — tap the mic button, speak, tap again to stop. You'll be
  asked for microphone permission the first time.
- **Upload** — drag in an MP3, WAV, M4A, MP4, MOV, or any file your browser
  can select; video files have their audio extracted automatically.

Either path sends the audio to `/transcribe`, then automatically calls
`/summarize` and shows the transcript and key points side by side.

## 3. Better summaries (optional)

The local BART summarizer works out of the box with no API key, but a real
LLM gives cleaner, more structured key points. Set an environment variable
before starting the backend:

```bash
export OPENAI_API_KEY=sk-...
python3 app.py
```

If you'd rather use IBM watsonx and Llama 3, the way you already built in
the STT lab — the bottom of `app.py` has the exact code to drop in.

## 4. Configuration

Environment variables, all optional:

| Variable | Default | Purpose |
|---|---|---|
| `WHISPER_MODEL` | `openai/whisper-base` | Swap for `openai/whisper-tiny.en` (faster) or `openai/whisper-large-v3` (more accurate) |
| `SUMMARY_MODEL` | `facebook/bart-large-cnn` | Local fallback summarizer |
| `OPENAI_API_KEY` | unset | If set, summaries use OpenAI instead of the local model |
| `PORT` | `5000` | Backend port |
| `MAX_UPLOAD_MB` | `200` | Max upload size |

## 5. Deploying

For real use beyond your own machine: host `backend/` on any server with a
GPU if you want speed (Render, Railway, an EC2 box, etc.), and host
`frontend/index.html` anywhere static — Netlify, Vercel, GitHub Pages, or
even TOL's own hosting. Point the "Backend" field in the app at your
deployed API URL. Add HTTPS in front of the backend before recording real
client calls with it — browsers block microphone access on plain HTTP
except on `localhost`.
