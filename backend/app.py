"""
Confero backend
----------------
Two endpoints:

  POST /transcribe   multipart/form-data, field "audio" -> { "transcript": str }
  POST /summarize     application/json { "transcript": str } -> { "key_points": [str, ...] }

Transcription uses OpenAI's Whisper via Hugging Face Transformers, the same
approach as the Business AI Meeting Companion STT lab. ffmpeg normalizes any
uploaded audio/video into 16kHz mono WAV before it hits the model, so MP3,
M4A, MP4, MOV, and browser-recorded WEBM all work.

Summarization tries OpenAI's API first (if OPENAI_API_KEY is set) because it
gives cleaner, more structured key points. If no key is set, it falls back to
a local Transformers summarizer (facebook/bart-large-cnn) so the app still
works fully offline. See the notes at the bottom to swap in IBM watsonx /
Llama 3 instead, following the same pattern as the lab.
"""

import os
import shutil
import subprocess
import tempfile
import re

from flask import Flask, request, jsonify
from flask_cors import CORS
from werkzeug.utils import secure_filename

app = Flask(__name__)
CORS(app)  # allow the frontend (served from a different origin/file) to call this API

WHISPER_MODEL = os.environ.get("WHISPER_MODEL", "openai/whisper-base")
SUMMARY_MODEL = os.environ.get("SUMMARY_MODEL", "facebook/bart-large-cnn")
OPENAI_API_KEY = os.environ.get("OPENAI_API_KEY")
MAX_CONTENT_LENGTH_MB = int(os.environ.get("MAX_UPLOAD_MB", "200"))

app.config["MAX_CONTENT_LENGTH"] = MAX_CONTENT_LENGTH_MB * 1024 * 1024

# ---------------------------------------------------------------------------
# ffmpeg resolution
# ---------------------------------------------------------------------------
# Known-good fallback if ffmpeg isn't resolvable on PATH (Windows PATH changes
# sometimes don't propagate to already-running shells/processes).
# Override with the FFMPEG_PATH env var if ffmpeg lives somewhere else
# (e.g. a different machine, Linux/Mac deployment, or CI).
_FFMPEG_FALLBACK = (
    r"C:\Users\HomePC\AppData\Local\Microsoft\WinGet\Packages\\"
    r"Gyan.FFmpeg_Microsoft.Winget.Source_8wekyb3d8bbwe\\"
    r"ffmpeg-9.0-full_build\bin\ffmpeg.exe"
)


def resolve_ffmpeg() -> str:
    """Find a usable ffmpeg executable: env var > PATH > known fallback."""
    candidate = os.environ.get("FFMPEG_PATH") or shutil.which("ffmpeg") or _FFMPEG_FALLBACK
    if not os.path.isfile(candidate):
        raise RuntimeError(
            f"ffmpeg executable not found (looked for: {candidate}). "
            "Set the FFMPEG_PATH environment variable to its full path, "
            "or install ffmpeg and ensure it's on PATH."
        )
    return candidate


# ---------------------------------------------------------------------------
# Lazy-loaded models (loaded once, on first request, so server boot is fast)
# ---------------------------------------------------------------------------
_asr_pipe = None
_summary_pipe = None


def get_asr_pipeline():
    global _asr_pipe
    if _asr_pipe is None:
        from transformers import pipeline
        _asr_pipe = pipeline(
            "automatic-speech-recognition",
            model=WHISPER_MODEL,
            chunk_length_s=30,
        )
    return _asr_pipe


def get_summary_pipeline():
    global _summary_pipe
    if _summary_pipe is None:
        from transformers import pipeline
        _summary_pipe = pipeline("summarization", model=SUMMARY_MODEL)
    return _summary_pipe


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def convert_to_wav(input_path: str, output_path: str):
    """Use ffmpeg to normalize any audio/video file into 16kHz mono WAV."""
    ffmpeg_exe = resolve_ffmpeg()
    cmd = [
        ffmpeg_exe, "-y", "-i", input_path,
        "-ar", "16000", "-ac", "1",
        "-vn",  # drop any video stream, audio only
        output_path,
    ]
    result = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    if result.returncode != 0:
        raise RuntimeError(
            "ffmpeg could not process this file: " + result.stderr.decode(errors="ignore")[-500:]
        )


def naive_key_points(transcript: str, max_points: int = 6):
    """Fallback bullet extraction when no summarizer is available at all."""
    sentences = re.split(r"(?<=[.!?])\s+", transcript.strip())
    sentences = [s.strip() for s in sentences if len(s.strip()) > 25]
    return sentences[:max_points] if sentences else [transcript.strip()[:200]]


def summarize_with_openai(transcript: str):
    from openai import OpenAI
    client = OpenAI(api_key=OPENAI_API_KEY)
    prompt = (
        "You summarize meeting transcripts. Read the transcript below and return "
        "4-8 concise key points (decisions, action items, and important facts), "
        "one per line, no numbering or bullet characters.\n\n"
        f"Transcript:\n{transcript}"
    )
    resp = client.chat.completions.create(
        model=os.environ.get("OPENAI_SUMMARY_MODEL", "gpt-4o-mini"),
        messages=[{"role": "user", "content": prompt}],
        temperature=0.2,
    )
    text = resp.choices[0].message.content.strip()
    points = [line.strip("-• \t") for line in text.split("\n") if line.strip()]
    return points


def summarize_with_bart(transcript: str):
    pipe = get_summary_pipeline()
    # BART has a ~1024 token input limit; chunk long transcripts and summarize each piece
    words = transcript.split()
    chunk_size = 700
    chunks = [" ".join(words[i:i + chunk_size]) for i in range(0, len(words), chunk_size)] or [transcript]

    summaries = []
    for chunk in chunks:
        if not chunk.strip():
            continue
        out = pipe(chunk, max_length=120, min_length=25, do_sample=False)
        summaries.append(out[0]["summary_text"])

    combined = " ".join(summaries)
    points = re.split(r"(?<=[.!?])\s+", combined.strip())
    return [p.strip() for p in points if p.strip()]


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------
@app.route("/health", methods=["GET"])
def health():
    return jsonify({"status": "ok"})


@app.route("/transcribe", methods=["POST"])
def transcribe():
    if "audio" not in request.files:
        return jsonify({"error": "No audio file was included in the request."}), 400

    file = request.files["audio"]
    if file.filename == "":
        return jsonify({"error": "No file selected."}), 400

    filename = secure_filename(file.filename) or "upload"

    with tempfile.TemporaryDirectory() as tmp_dir:
        input_path = os.path.join(tmp_dir, filename)
        wav_path = os.path.join(tmp_dir, "normalized.wav")
        file.save(input_path)

        try:
            convert_to_wav(input_path, wav_path)
        except RuntimeError as e:
            return jsonify({"error": str(e)}), 400

        try:
            import soundfile as sf
            audio_array, sampling_rate = sf.read(wav_path, dtype="float32")
            pipe = get_asr_pipeline()
            result = pipe({"array": audio_array, "sampling_rate": sampling_rate}, batch_size=8)
            transcript = result["text"].strip()
        except Exception as e:
            return jsonify({"error": f"Transcription failed: {e}"}), 500

    return jsonify({"transcript": transcript})


@app.route("/summarize", methods=["POST"])
def summarize():
    data = request.get_json(silent=True) or {}
    transcript = (data.get("transcript") or "").strip()

    if not transcript:
        return jsonify({"error": "No transcript text was provided."}), 400

    try:
        if OPENAI_API_KEY:
            key_points = summarize_with_openai(transcript)
        else:
            key_points = summarize_with_bart(transcript)
    except Exception as e:
        # Last-resort fallback so the app never fully breaks
        key_points = naive_key_points(transcript)
        key_points.append(f"(summarizer fell back to a simple extract: {e})")

    return jsonify({"key_points": key_points})


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=port, debug=True)


# ---------------------------------------------------------------------------
# Swapping in IBM watsonx / Llama 3 for summarization (as in the STT lab)
# ---------------------------------------------------------------------------
# Replace summarize_with_bart() with something like:
#
#   from ibm_watson_machine_learning.foundation_models import Model
#   from ibm_watson_machine_learning.foundation_models.extensions.langchain import WatsonxLLM
#   from ibm_watson_machine_learning.metanames import GenTextParamsMetaNames as GenParams
#
#   my_credentials = {"url": "https://us-south.ml.cloud.ibm.com"}
#   params = {GenParams.MAX_NEW_TOKENS: 300, GenParams.TEMPERATURE: 0.1}
#   llama_model = Model(
#       model_id="meta-llama/llama-3-2-11b-vision-instruct",
#       credentials=my_credentials,
#       params=params,
#       project_id="skills-network",
#   )
#   llm = WatsonxLLM(llama_model)
#   key_points_text = llm(f"List the key points of this meeting:\n{transcript}")