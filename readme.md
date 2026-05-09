# YouTube Video Summarizer

A FastAPI-based web service that summarizes YouTube videos using OpenAI's GPT API.

## Features

- Accept YouTube video URLs
- Extract transcript from videos automatically
- Generate comprehensive summaries using OpenAI GPT-3.5-Turbo
- RESTful API endpoints
- CORS enabled for cross-origin requests

## Prerequisites

- Python 3.8+
- OpenAI API key
- Virtual environment (recommended)

## Installation

1. **Create and activate virtual environment:**
   ```bash
   python -m venv venv
   
   # On Windows
   venv\Scripts\activate
   
   # On macOS/Linux
   source venv/bin/activate
   ```

2. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

3. **Configure environment variables:**
   - The `.env` file should already contain your OpenAI API key
   - Ensure `OPENAI_API_KEY` is set correctly

## Usage

### Running the server with Uvicorn

```bash
# Start the server on port 8000
uvicorn main:app --reload

# Or specify custom host and port
uvicorn main:app --host 0.0.0.0 --port 8000
```

The server will start on `http://localhost:8000`

### API Endpoints

#### 1. Health Check
- **GET** `/`
- Returns basic service information
- No authentication required

#### 2. Health Check (Detailed)
- **GET** `/health`
- Returns detailed health status including API configuration
- No authentication required

#### 3. Summarize Video
- **POST** `/summarize`
- Accepts a YouTube URL and returns a comprehensive summary
- Request body:
  ```json
  {
    "url": "https://www.youtube.com/watch?v=VIDEO_ID",
    "max_words": 500
  }
  ```
- Response:
  ```json
  {
    "success": true,
    "video_url": "https://www.youtube.com/watch?v=VIDEO_ID",
    "summary": "Comprehensive summary of the video...",
    "transcript_length": 5000,
    "summary_length": 450,
    "message": "Video summarized successfully"
  }
  ```

### Example Requests

Using `curl`:
```bash
# Health check
curl http://localhost:8000/

# Summarize a video
curl -X POST http://localhost:8000/summarize \
  -H "Content-Type: application/json" \
  -d '{
    "url": "https://www.youtube.com/watch?v=VIDEO_ID",
    "max_words": 500
  }'
```

Using Python:
```python
import requests

url = "http://localhost:8000/summarize"
payload = {
    "url": "https://www.youtube.com/watch?v=VIDEO_ID",
    "max_words": 500
}

response = requests.post(url, json=payload)
print(response.json())
```

## Project Structure

```
rafel/
├── main.py                    # FastAPI application entry point
├── requirements.txt           # Python dependencies
├── .env                       # Environment variables (API keys)
├── readme.md                  # This file
└── services/
    ├── __init__.py
    ├── youtube_service.py     # YouTube transcript extraction
    └── summarizer_service.py  # OpenAI API integration
```

## How It Works

1. **YouTube Transcript Extraction**: Uses `youtube-transcript-api` to extract the video transcript
2. **Text Summarization**: Sends the transcript to OpenAI's GPT-3.5-Turbo model with a specific prompt for comprehensive summarization
3. **Response**: Returns the summary along with metadata (transcript length, summary length)

## Error Handling

The API handles various error scenarios:
- Invalid YouTube URLs
- Videos with disabled transcripts
- Missing or unavailable transcripts
- OpenAI API errors
- Network issues

All errors return appropriate HTTP status codes and descriptive error messages.

## API Documentation

Once the server is running, visit:
- **Swagger UI**: http://localhost:8000/docs
- **ReDoc**: http://localhost:8000/redoc

These provide interactive API documentation where you can test endpoints directly.

## Security Notes

- Keep your OpenAI API key secure - never commit it to version control
- The `.env` file should never be committed (add to `.gitignore`)
- For production, use environment variables or secure secret management systems

## Troubleshooting

### Issue: "Invalid YouTube URL"
- Ensure the URL is a valid YouTube link
- Supported formats:
  - `https://www.youtube.com/watch?v=VIDEO_ID`
  - `https://youtu.be/VIDEO_ID`
  - `https://www.youtube.com/embed/VIDEO_ID`

### Issue: "Transcripts are disabled for this video"
- The video owner has disabled public transcripts
- Try with a different video

### Issue: OpenAI API errors
- Verify your API key is correct
- Check your API usage and quota on the OpenAI dashboard
- Ensure you have sufficient API credits

## License

MIT License

## Author

YouTube Video Summarizer API
