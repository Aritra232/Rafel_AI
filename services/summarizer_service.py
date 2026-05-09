"""
summarizer_service.py
─────────────────────────────────────────────────────────────────
Handles:
  • summarize_text(transcript, target_words) — GPT-4o-mini summary
  • detect_category(summary)                 — classify into 9 categories
  • summarize_transcript(transcript, url)    — full pipeline (no TTS here)
"""

import os
from openai import OpenAI
from dotenv import load_dotenv

load_dotenv()

# ── Categories ────────────────────────────────────────────────────────────────
CATEGORIES = [
    "Technology",
    "Education",
    "Entertainment",
    "News & Politics",
    "Science",
    "Health & Fitness",
    "Business & Finance",
    "Sports",
    "Others",
]


def get_client() -> OpenAI:
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        raise ValueError("OPENAI_API_KEY not set. Add it to your .env file.")
    return OpenAI(api_key=api_key)


# ── Summarization ─────────────────────────────────────────────────────────────

def summarize_text(transcript: str, target_words: int) -> str:
    """
    Summarize transcript with GPT-4o-mini.
    target_words is derived from video duration so the TTS audio
    matches the proportional length requirement.
    """
    client = get_client()

    # Safety truncation for very long transcripts
    words = transcript.split()
    if len(words) > 12000:
        print(f"[summarizer] Transcript {len(words)} words → truncating to 12 000")
        transcript = " ".join(words[:12000])

    prompt = f"""Please provide a comprehensive summary of the following video transcript.
The summary MUST be approximately {target_words} words — this is important because it controls the audio playback length.
Use clear sections where applicable (e.g., Overview, Key Points, Conclusion).
Write in a natural, flowing style suitable for text-to-speech narration.

Transcript:
{transcript}

Comprehensive Summary ({target_words} words):"""

    response = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[
            {
                "role": "system",
                "content": (
                    "You are an expert content summarizer. "
                    "Create comprehensive, well-structured summaries of video transcripts. "
                    "Always match the requested word count as closely as possible."
                )
            },
            {"role": "user", "content": prompt}
        ],
        temperature=0.5,
        max_tokens=min(target_words * 2, 3000)   # generous token budget
    )

    summary = response.choices[0].message.content
    print(f"[summarizer] ✓ Summary: {len(summary.split())} words (target: {target_words})")
    return summary


# ── Category Detection ────────────────────────────────────────────────────────

def detect_category(summary: str) -> str:
    """
    Classify the video summary into one of the predefined categories.
    Falls back to 'Others' if no strong match.
    """
    client = get_client()
    category_list = "\n".join(f"- {c}" for c in CATEGORIES)

    prompt = f"""Based on the video summary below, choose EXACTLY ONE category from the list.
If the content does not clearly fit any of the first 8 categories, choose 'Others'.
Reply with ONLY the category name — nothing else.

Categories:
{category_list}

Video Summary:
{summary[:1500]}

Category:"""

    response = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[
            {"role": "system", "content": "You are a video classifier. Reply with only the category name."},
            {"role": "user", "content": prompt}
        ],
        temperature=0.0,
        max_tokens=20
    )

    raw = response.choices[0].message.content.strip()
    for cat in CATEGORIES:
        if cat.lower() in raw.lower():
            print(f"[summarizer] ✓ Category: {cat}")
            return cat
    print(f"[summarizer] Category fallback → Others (raw: '{raw}')")
    return "Others"


# ── Master Pipeline (text only — TTS is in audio_service) ─────────────────────

def summarize_transcript(transcript: str, target_words: int) -> dict:
    """
    Summarize + categorize. Returns dict with summary text and metadata.
    TTS / MP3 generation is handled separately in audio_service.py.
    """
    summary = summarize_text(transcript, target_words)
    category = detect_category(summary)

    return {
        "summary": summary,
        "category": category,
        "transcript_length": len(transcript.split()),
        "summary_length": len(summary.split()),
    }