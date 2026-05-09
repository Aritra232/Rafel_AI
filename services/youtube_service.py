"""
youtube_service.py
─────────────────────────────────────────────────────────────────
Handles:
  • Extracting YouTube video ID from URL
  • Downloading audio via yt-dlp
  • Converting audio format if needed (ffmpeg fallback)
  • Transcribing audio with OpenAI Whisper-1
"""

import re
import os
import tempfile
import subprocess
from openai import OpenAI
from dotenv import load_dotenv

load_dotenv()


def get_client() -> OpenAI:
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        raise ValueError("OPENAI_API_KEY not set. Add it to your .env file.")
    return OpenAI(api_key=api_key)


def extract_video_id(url: str) -> str:
    """Extract YouTube video ID from various URL formats."""
    patterns = [
        r'(?:youtube\.com\/watch\?v=|youtu\.be\/|youtube\.com\/embed\/)([^&\n?#]+)',
    ]
    for pattern in patterns:
        match = re.search(pattern, url)
        if match:
            return match.group(1)
    raise ValueError("Invalid YouTube URL format")


def download_audio_from_youtube(url: str) -> str:
    """
    Download best-quality audio from YouTube via yt-dlp.
    Returns the path to the downloaded audio file.
    """
    try:
        print(f"[yt-dlp] Downloading audio: {url}")
        temp_dir = tempfile.gettempdir()
        output_template = os.path.join(temp_dir, "yt_audio_%(id)s.%(ext)s")

        result = subprocess.run(
            [
                "yt-dlp",
                "-f", "bestaudio/best",
                "-o", output_template,
                "--no-playlist",
                url,
            ],
            capture_output=True, text=True, timeout=300
        )

        if result.returncode != 0:
            print(f"[yt-dlp] stderr: {result.stderr}")
            raise Exception(f"yt-dlp error: {result.stderr}")

        # Pick the most recently modified yt_audio_* file
        candidates = [
            os.path.join(temp_dir, f)
            for f in os.listdir(temp_dir)
            if f.startswith("yt_audio_") and os.path.isfile(os.path.join(temp_dir, f))
        ]
        if not candidates:
            raise Exception("Downloaded audio file not found in temp directory")

        latest = max(candidates, key=os.path.getmtime)
        size_mb = os.path.getsize(latest) / 1024 / 1024
        print(f"[yt-dlp] ✓ Downloaded: {latest}  ({size_mb:.1f} MB)")
        return latest

    except subprocess.TimeoutExpired:
        raise Exception("Download timeout — video may be too long")
    except FileNotFoundError:
        raise Exception("yt-dlp not found. Install: pip install yt-dlp")
    except Exception as e:
        raise Exception(f"Audio download error: {str(e)}")


def convert_to_supported_format(audio_path: str) -> str:
    """
    Whisper supports: mp3, mp4, mpeg, mpga, m4a, wav, webm, ogg.
    If the downloaded file uses another container, convert it to mp3 via ffmpeg.
    """
    ext = os.path.splitext(audio_path)[1].lower()
    supported = {".mp3", ".mp4", ".mpeg", ".mpga", ".m4a", ".wav", ".webm", ".ogg"}

    if ext in supported:
        return audio_path

    print(f"[ffmpeg] Converting {ext} → mp3")
    mp3_path = os.path.splitext(audio_path)[0] + ".mp3"
    try:
        result = subprocess.run(
            ["ffmpeg", "-i", audio_path, "-q:a", "0", "-map", "a", mp3_path, "-y"],
            capture_output=True, text=True, timeout=120
        )
        if result.returncode == 0 and os.path.exists(mp3_path):
            os.remove(audio_path)
            print(f"[ffmpeg] ✓ Converted → {mp3_path}")
            return mp3_path
        print(f"[ffmpeg] Conversion failed — using original ({ext})")
        return audio_path
    except Exception as e:
        print(f"[ffmpeg] Not available ({e}) — using original")
        return audio_path


def transcribe_audio_with_whisper(audio_path: str) -> str:
    """
    Transcribe audio file using OpenAI Whisper-1.
    Handles format conversion and enforces the 25 MB API limit.
    """
    audio_path = convert_to_supported_format(audio_path)
    size_mb = os.path.getsize(audio_path) / 1024 / 1024
    ext = os.path.splitext(audio_path)[1].lower()
    print(f"[Whisper] File: {audio_path}  |  {size_mb:.1f} MB  |  {ext}")

    if size_mb > 24:
        raise Exception(
            f"Audio too large ({size_mb:.1f} MB). "
            "Whisper limit is 25 MB — try a video shorter than ~30 min."
        )

    client = get_client()
    print("[Whisper] Sending to OpenAI Whisper API...")
    with open(audio_path, "rb") as f:
        transcript = client.audio.transcriptions.create(
            model="whisper-1",
            file=f,
            language="en"
        )

    text = transcript.text
    print(f"[Whisper] ✓ Transcribed {len(text.split())} words")
    return text


def extract_and_get_transcript(url: str) -> str:
    """
    Full pipeline: YouTube URL → download audio → Whisper transcript.
    Cleans up temp audio file after transcription.
    """
    audio_path = None
    try:
        audio_path = download_audio_from_youtube(url)
        return transcribe_audio_with_whisper(audio_path)
    finally:
        if audio_path and os.path.exists(audio_path):
            try:
                os.remove(audio_path)
                print(f"[cleanup] Removed: {audio_path}")
            except Exception:
                pass