"""
main.py — YouTube Video Summarizer API  v4.0
─────────────────────────────────────────────────────────────────────────────
Pipeline:
  1. POST /summarize  { "url": "..." }
  2. yt-dlp   → fetch video duration (metadata only, no download)
  3. audio_service → calculate target summary word-count from duration
  4. yt-dlp   → download audio
  5. Whisper  → transcribe audio to text
  6. GPT-4o-mini → summarize to target_words (proportional to video length)
  7. GPT-4o-mini → detect category (9 categories + Others)
  8. OpenAI TTS → convert summary to MP3
  9. Return summary, category, audio_url, download_url

Proportionality rule (45 min video → 5 min audio):
  audio_minutes = video_minutes / 9
  target_words  = audio_minutes × 140 words/min
─────────────────────────────────────────────────────────────────────────────
"""

import os
import uuid
from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field
from dotenv import load_dotenv

from services.youtube_service import extract_and_get_transcript
from services.summarizer_service import summarize_transcript, CATEGORIES
from services.audio_service import get_target_words, text_to_speech_mp3

load_dotenv()

# ── App ────────────────────────────────────────────────────────────────────────
app = FastAPI(
    title="YouTube Video Summarizer",
    description=(
        "**Pipeline:** YouTube URL → Whisper transcription → GPT-4o-mini summary → "
        "Category detection → TTS MP3\n\n"
        "**Audio length is proportional to video length** "
        "(45-min video → 5-min audio, ratio 1:9)."
    ),
    version="4.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ── In-memory audio registry  { audio_id: mp3_file_path } ─────────────────────
_audio_store: dict[str, str] = {}


# ── Models ─────────────────────────────────────────────────────────────────────
class YouTubeURLRequest(BaseModel):
    url: str = Field(
        ...,
        description="Full YouTube video URL",
        examples=["https://www.youtube.com/watch?v=14tELYrXX2I"],
    )

    model_config = {
        "json_schema_extra": {
            "example": {"url": "https://www.youtube.com/watch?v=14tELYrXX2I"}
        }
    }


class SummaryResponse(BaseModel):
    success: bool
    video_url: str
    category: str
    summary: str
    transcript_length: int       # words in original transcript
    summary_length: int          # words in generated summary
    estimated_audio_minutes: float
    audio_url: str               # stream / play in browser
    download_url: str            # triggers MP3 download
    message: str


# ── Endpoints ──────────────────────────────────────────────────────────────────

@app.get("/", tags=["Health"])
def root():
    return {
        "status": "OK",
        "version": "4.0.0",
        "service": "YouTube Video Summarizer",
        "audio_rule": "video_minutes / 9 = audio_minutes  (e.g. 45 min → 5 min)",
        "categories": CATEGORIES,
        "usage": 'POST /summarize  →  { "url": "<YouTube URL>" }',
    }


@app.get("/health", tags=["Health"])
def health_check():
    api_key = os.getenv("OPENAI_API_KEY")
    return {
        "status": "healthy",
        "openai_configured": bool(api_key),
        "key_preview": f"{api_key[:8]}..." if api_key else "NOT SET",
        "categories": CATEGORIES,
    }


@app.post("/summarize", response_model=SummaryResponse, tags=["Summarization"])
async def summarize_video(request: YouTubeURLRequest, req: Request):
    """
    Summarize a YouTube video with proportional audio output.

    **Steps:**
    1. Fetch video duration (yt-dlp metadata — fast, no download)
    2. Calculate target word count → `audio_minutes = video_minutes / 9`
    3. Download audio & transcribe with **Whisper**
    4. Summarize to target length with **GPT-4o-mini**
    5. Classify into one of 9 categories
    6. Convert summary to **MP3** via OpenAI TTS
    7. Return summary + `audio_url` (play) and `download_url` (save MP3)
    """
    url = request.url.strip()

    if "youtube.com" not in url and "youtu.be" not in url:
        raise HTTPException(
            status_code=400,
            detail="Invalid YouTube URL — must contain 'youtube.com' or 'youtu.be'."
        )

    try:
        sep = "=" * 58
        print(f"\n{sep}")
        print(f"[API] Processing: {url}")

        # ── Step 1: Transcribe ─────────────────────────────────────────────────
        print("[API] Step 1 — Downloading & transcribing audio (Whisper)...")
        transcript = extract_and_get_transcript(url)

        if not transcript or not transcript.strip():
            raise HTTPException(
                status_code=400,
                detail="Could not extract transcript from this video."
            )
        print(f"[API] Transcript ready: {len(transcript.split())} words")

        # ── Step 2: Calculate proportional target word-count ──────────────────
        print("[API] Step 2 — Calculating proportional summary length...")
        target_words = get_target_words(url, transcript)
        estimated_audio_min = round(target_words / 140, 1)

        # ── Step 3: Summarize + Categorize ────────────────────────────────────
        print(f"[API] Step 3 — Summarizing to ~{target_words} words & categorizing...")
        result = summarize_transcript(transcript, target_words)

        # ── Step 4: TTS → MP3 ─────────────────────────────────────────────────
        print("[API] Step 4 — Generating MP3 via TTS...")
        mp3_path = text_to_speech_mp3(result["summary"])

        # ── Register audio ─────────────────────────────────────────────────────
        audio_id = uuid.uuid4().hex
        _audio_store[audio_id] = mp3_path

        print(f"[API] ✓ Done — category: {result['category']} | "
              f"summary: {result['summary_length']} words | "
              f"audio ≈ {estimated_audio_min} min")
        print(f"{sep}\n")

        base_url = str(req.base_url).rstrip("/")

        return SummaryResponse(
            success=True,
            video_url=url,
            category=result["category"],
            summary=result["summary"],
            transcript_length=result["transcript_length"],
            summary_length=result["summary_length"],
            estimated_audio_minutes=estimated_audio_min,
            audio_url=f"{base_url}/audio/{audio_id}.mp3",
            download_url=f"{base_url}/audio/{audio_id}/download",
            message="Video summarized successfully",
        )

    except HTTPException:
        raise
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        print(f"[API] ERROR: {e}")
        raise HTTPException(status_code=500, detail=f"Processing error: {str(e)}")


# ── Audio Endpoints ────────────────────────────────────────────────────────────

@app.get(
    "/audio/{audio_id}.mp3",
    tags=["Audio"],
    summary="Stream/play the summary MP3",
    response_class=FileResponse,
)
def stream_audio(audio_id: str):
    """
    Stream the summary audio in the browser.
    Paste this URL into an `<audio src="...">` tag or open it directly.
    """
    mp3_path = _audio_store.get(audio_id)
    if not mp3_path or not os.path.exists(mp3_path):
        raise HTTPException(
            status_code=404,
            detail="Audio not found — it may have expired (server restart clears the store)."
        )
    return FileResponse(
        path=mp3_path,
        media_type="audio/mpeg",
        headers={"Content-Disposition": 'inline; filename="summary.mp3"'},
    )


@app.get(
    "/audio/{audio_id}/download",
    tags=["Audio"],
    summary="Download the summary MP3",
    response_class=FileResponse,
)
def download_audio(audio_id: str):
    """
    Download the summary as an MP3 file (triggers browser save dialog).
    """
    mp3_path = _audio_store.get(audio_id)
    if not mp3_path or not os.path.exists(mp3_path):
        raise HTTPException(
            status_code=404,
            detail="Audio not found — it may have expired (server restart clears the store)."
        )
    return FileResponse(
        path=mp3_path,
        media_type="audio/mpeg",
        filename="summary.mp3",
        headers={"Content-Disposition": 'attachment; filename="summary.mp3"'},
    )


# ── Dev entry-point ────────────────────────────────────────────────────────────
if __name__ == "__main__":
    import uvicorn
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)