"""
Quick test: Check if the OpenAI API key supports Whisper
Creates a tiny silent WAV and sends to Whisper API
"""
import os
import struct
import wave
import tempfile
from openai import OpenAI
from dotenv import load_dotenv

load_dotenv()

def create_test_wav(path: str, duration_sec: float = 1.0):
    """Create a tiny silent WAV file for testing."""
    sample_rate = 16000
    num_samples = int(sample_rate * duration_sec)
    with wave.open(path, 'w') as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)  # 16-bit
        wf.setframerate(sample_rate)
        wf.writeframes(b'\x00\x00' * num_samples)

def test_whisper_access():
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        print("❌ OPENAI_API_KEY not set in .env")
        return False

    print(f"✓ API Key found: {api_key[:8]}...")

    client = OpenAI(api_key=api_key)

    # Create a silent test WAV
    tmp = tempfile.NamedTemporaryFile(suffix='.wav', delete=False)
    tmp.close()
    create_test_wav(tmp.name)

    print(f"✓ Test WAV created: {tmp.name}")
    print("  Sending to Whisper API...")

    try:
        with open(tmp.name, 'rb') as f:
            response = client.audio.transcriptions.create(
                model="whisper-1",
                file=f,
            )
        print(f"✅ Whisper API works! Response: '{response.text}' (empty = silent audio, that's OK)")
        return True
    except Exception as e:
        print(f"❌ Whisper API error: {e}")
        return False
    finally:
        os.unlink(tmp.name)

if __name__ == "__main__":
    ok = test_whisper_access()
    exit(0 if ok else 1)