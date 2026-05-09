"""
audio_service.py
─────────────────────────────────────────────────────────────────
Handles:
  1. Fetching video duration (seconds) via yt-dlp metadata
  2. Calculating target summary word-count from video duration
  3. Converting summary text to MP3 via OpenAI TTS
     → MP3 files are saved locally in  <project_root>/audio_outputs/

Proportionality rule (user requirement):
    45-min video  →  5-min audio
    ratio  =  video_minutes / 9   →   audio_minutes = video_minutes / 9
    TTS speaks ≈ 140 words / minute
    ∴  target_words = (video_seconds / 60 / 9) * 140

Bounds:  minimum 100 words  |  maximum 2 000 words
"""

import os
import uuid
import subprocess
from pathlib import Path
from openai import OpenAI
from dotenv import load_dotenv

load_dotenv()

# ── Local output folder  (<project_root>/audio_outputs/) ──────────────────────
AUDIO_OUTPUT_DIR = Path(__file__).resolve().parent.parent / "audio_outputs"
AUDIO_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# ── Constants ──────────────────────────────────────────────────────────────────
TTS_WORDS_PER_MINUTE  = 140     # Average OpenAI TTS speaking rate
AUDIO_PER_VIDEO_RATIO = 9       # video_min / 9 = audio_min  (45 min → 5 min)
MIN_SUMMARY_WORDS     = 100
MAX_SUMMARY_WORDS     = 2000
TTS_CHAR_LIMIT        = 4000    # OpenAI TTS API limit per request


def get_client() -> OpenAI:
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        raise ValueError("OPENAI_API_KEY not set. Add it to your .env file.")
    return OpenAI(api_key=api_key)


# ── Duration Fetching ──────────────────────────────────────────────────────────

def get_video_duration_seconds(url: str) -> float | None:
    """
    Fetch video duration in seconds using yt-dlp metadata (no audio download).
    Returns None if it cannot be determined.
    """
    try:
        print("[audio] Fetching video duration via yt-dlp...")
        result = subprocess.run(
            ["yt-dlp", "--no-download", "--print", "%(duration)s", "--no-playlist", url],
            capture_output=True, text=True, timeout=30
        )
        raw = result.stdout.strip()
        if raw and raw not in ("NA", "None", ""):
            duration = float(raw)
            print(f"[audio] Video duration: {duration:.0f}s  ({duration/60:.1f} min)")
            return duration
        print("[audio] yt-dlp returned no duration — using transcript fallback")
        return None
    except Exception as e:
        print(f"[audio] Duration fetch failed: {e} — using transcript fallback")
        return None


def estimate_duration_from_transcript(transcript: str) -> float:
    """
    Fallback: estimate video duration from transcript word count.
    Average human speech ≈ 130 words / minute.
    """
    words = len(transcript.split())
    estimated = (words / 130) * 60
    print(f"[audio] Estimated duration from transcript: {estimated:.0f}s "
          f"({estimated/60:.1f} min) based on {words} words")
    return estimated


# ── Word Count Calculation ─────────────────────────────────────────────────────

def calculate_target_words(video_duration_seconds: float) -> int:
    """
    Convert video duration → target summary word count.

        audio_minutes = video_minutes / AUDIO_PER_VIDEO_RATIO
        target_words  = audio_minutes * TTS_WORDS_PER_MINUTE

    Examples:
        45 min → 5.0 min audio → 700 words
        10 min → 1.1 min audio → 156 words
        90 min → 10.0 min audio → 1400 words
    """
    video_minutes = video_duration_seconds / 60
    audio_minutes = video_minutes / AUDIO_PER_VIDEO_RATIO
    target_words  = int(audio_minutes * TTS_WORDS_PER_MINUTE)
    target_words  = max(MIN_SUMMARY_WORDS, min(MAX_SUMMARY_WORDS, target_words))

    print(f"[audio] Target: {target_words} words "
          f"≈ {target_words / TTS_WORDS_PER_MINUTE:.1f} min audio "
          f"for {video_minutes:.1f} min video")
    return target_words


def get_target_words(url: str, transcript: str) -> int:
    """
    Get video duration (yt-dlp or transcript fallback), then compute target words.
    """
    duration = get_video_duration_seconds(url)
    if duration is None:
        duration = estimate_duration_from_transcript(transcript)
    return calculate_target_words(duration)


# ── TTS → MP3 (saved locally) ─────────────────────────────────────────────────

def text_to_speech_mp3(text: str) -> str:
    """
    Convert summary text to an MP3 file using OpenAI TTS.
    Long text is split into ≤4000-char chunks; all chunks are concatenated
    into a single MP3 file.

    Files are saved to:
        <project_root>/audio_outputs/summary_<uuid>.mp3

    Returns:
        Absolute path to the saved MP3 file.
    """
    client = get_client()
    print(f"[TTS] Converting {len(text.split())} words to speech...")

    # ── Split into sentence-aware chunks ──────────────────────────────────────
    chunks: list[str] = []
    remaining = text.strip()
    while len(remaining) > TTS_CHAR_LIMIT:
        split_at = remaining.rfind(". ", 0, TTS_CHAR_LIMIT)
        if split_at == -1:
            split_at = remaining.rfind(" ", 0, TTS_CHAR_LIMIT)
        if split_at == -1:
            split_at = TTS_CHAR_LIMIT
        chunks.append(remaining[: split_at + 1].strip())
        remaining = remaining[split_at + 1 :].strip()
    if remaining:
        chunks.append(remaining)

    print(f"[TTS] {len(chunks)} chunk(s) to synthesize")

    # ── Build output path inside audio_outputs/ ───────────────────────────────
    filename    = f"summary_{uuid.uuid4().hex}.mp3"
    output_path = AUDIO_OUTPUT_DIR / filename

    # ── Synthesize & write ────────────────────────────────────────────────────
    with open(output_path, "wb") as out_file:
        for i, chunk in enumerate(chunks, 1):
            print(f"[TTS] Chunk {i}/{len(chunks)}  ({len(chunk)} chars)...")
            response = client.audio.speech.create(
                model="tts-1",
                voice="alloy",
                input=chunk,
                response_format="mp3",
            )
            out_file.write(response.content)

    size_kb = output_path.stat().st_size / 1024
    print(f"[TTS] ✓ MP3 saved locally → {output_path}  ({size_kb:.0f} KB)")
    return str(output_path)