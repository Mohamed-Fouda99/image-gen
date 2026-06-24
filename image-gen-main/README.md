# Simple Gemini Interior Image Editor

This is a local FastAPI app for image-to-image interior design edits. It accepts a room image and a text prompt, sends exactly one image-editing request to Gemini, stores the generated image locally, and lets later requests modify the latest generated image by reusing the same `session_id`.

## Project Structure

```text
main.py
config.py
services/
  gemini_image_service.py
  image_processor.py
  session_service.py
templates/
  index.html
static/
  app.js
  style.css
sessions/
  .gitkeep
outputs/
  .gitkeep
tests/
  test_app.py
requirements.txt
.env.example
```

Runtime files are written under `sessions/` and `outputs/`. They are ignored by Git except for `.gitkeep` files.

## API

The application has one project API endpoint:

```text
POST /api/generate
```

It accepts `multipart/form-data` fields:

- `prompt`: required text instruction.
- `image`: required on the first request unless a valid `session_id` is supplied.
- `session_id`: optional UUID returned by a previous generation.

The root page `GET /` serves the browser UI. FastAPI's built-in docs routes are still available in development.

## First Request

```bash
curl -X POST http://127.0.0.1:8000/api/generate \
  -F "prompt=Redesign this room in a warm modern style" \
  -F "image=@room.jpg"
```

The server creates a new UUID session, validates and resizes the uploaded image, saves it as `sessions/{session_id}/original.jpg`, sends the processed image and prompt to Gemini, saves the generated result, and returns the session and image identifiers.

## Follow-Up Request

```bash
curl -X POST http://127.0.0.1:8000/api/generate \
  -F "session_id=SESSION_UUID" \
  -F "prompt=Make the sofa darker and keep everything else unchanged"
```

The server loads the latest generated image from that session, sends it with the new prompt to Gemini, saves a new generated image, updates `metadata.json`, and returns the same `session_id` with a new `generation_id`.

You may also upload a replacement `image` with an existing `session_id`. In that case the uploaded image becomes the new source for that request and is saved as `original.jpg` before generation.

## Response

Successful responses use this shape:

```json
{
  "success": true,
  "session_id": "SESSION_UUID",
  "generation_id": "GENERATION_UUID",
  "image_url": "/outputs/SESSION_UUID/GENERATION_UUID.png"
}
```

Errors use this shape:

```json
{
  "success": false,
  "error": {
    "code": "GENERATION_FAILED",
    "message": "The image could not be generated."
  }
}
```

## Session Metadata

Each session stores metadata in `sessions/{session_id}/metadata.json`:

```json
{
  "session_id": "SESSION_UUID",
  "created_at": "2026-06-23T12:00:00+00:00",
  "updated_at": "2026-06-23T12:01:00+00:00",
  "latest_image": "generation_1.png",
  "generations": [
    {
      "generation_id": "GENERATION_UUID",
      "prompt": "Redesign this room in a warm modern style",
      "filename": "generation_1.png",
      "created_at": "2026-06-23T12:01:00+00:00"
    }
  ]
}
```

Generated images are saved in both:

```text
sessions/{session_id}/generation_N.png
outputs/{session_id}/{generation_id}.png
```

The API returns only the public `/outputs/...` URL.

## Environment

Create `.env` from `.env.example`:

```dotenv
GEMINI_API_KEY=
GEMINI_IMAGE_MODEL=gemini-3.1-flash-image
MAX_IMAGE_DIMENSION=1280
MAX_UPLOAD_MB=20
REQUEST_TIMEOUT_SECONDS=180
MAX_PROMPT_CHARS=1000
```

`GEMINI_IMAGE_MODEL` is read from configuration at startup. The code does not hardcode the runtime model in multiple places.

## Installation

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
```

Edit `.env` and set `GEMINI_API_KEY`.

## Run

```bash
uvicorn main:app --host 127.0.0.1 --port 8000
```

Open:

```text
http://127.0.0.1:8000/
```

## Test

Unit tests mock Gemini and do not call the real API:

```bash
python -m compileall main.py services
python -m pytest -q
```

## Gemini Limitations

- Model availability depends on the configured Google account, region, quota, and billing state.
- Gemini may return text-only or blocked responses; the app treats those as `NO_IMAGE_RETURNED`.
- Image models may alter small room details even when prompted to preserve geometry.
- Real generation requires network access and a valid API key.
