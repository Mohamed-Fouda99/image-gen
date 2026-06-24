from __future__ import annotations

import logging
import uuid
from fastapi import FastAPI, File, Form, UploadFile
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from config import BASE_DIR, settings
from services.gemini_image_service import (
    GeminiImageError,
    GeminiImageService,
    MissingApiKeyError,
    NoImageReturnedError,
)
from services.image_processor import (
    ImageValidationError,
    image_dimensions,
    read_upload_limited,
    validate_and_prepare_image,
)
from services.session_service import SessionError, SessionService

settings.ensure_directories()

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s %(message)s",
)
logger = logging.getLogger(__name__)

app = FastAPI(title="Simple Gemini Interior Image Service", version="1.0.0")
app.mount("/static", StaticFiles(directory=settings.static_dir), name="static")
app.mount("/outputs", StaticFiles(directory=settings.outputs_dir), name="outputs")

session_service = SessionService(settings.sessions_dir, settings.outputs_dir)
gemini_service = GeminiImageService(
    api_key=settings.gemini_api_key,
    model=settings.gemini_image_model,
    timeout_seconds=settings.request_timeout_seconds,
)


def failure(message: str, status_code: int = 400, code: str = "GENERATION_FAILED") -> JSONResponse:
    return JSONResponse(
        status_code=status_code,
        content={"success": False, "error": {"code": code, "message": message}},
    )


@app.get("/", include_in_schema=False)
async def index() -> HTMLResponse:
    html = (settings.templates_dir / "index.html").read_text(encoding="utf-8")
    return HTMLResponse(html)


@app.post("/api/generate")
async def generate(
    session_id: str | None = Form(default=None),
    prompt: str = Form(default=""),
    image: UploadFile | None = File(default=None),
) -> JSONResponse:
    request_id = str(uuid.uuid4())
    clean_prompt = prompt.strip()
    if not clean_prompt:
        return failure("Please enter a design prompt.", code="MISSING_PROMPT")
    if len(clean_prompt) > settings.max_prompt_chars:
        return failure(
            f"Please keep the prompt under {settings.max_prompt_chars} characters.",
            code="PROMPT_TOO_LONG",
        )
    if image is None and not session_id:
        return failure("Please upload a room image for the first generation.", code="MISSING_IMAGE")

    try:
        session = session_service.get_or_create_session(session_id)

        if image is not None:
            uploaded = await read_upload_limited(image, settings.max_upload_mb)
            source = validate_and_prepare_image(
                uploaded,
                max_dimension=settings.max_image_dimension,
                max_upload_mb=settings.max_upload_mb,
            )
            session_service.save_original(session.session_id, source.data)
            source_bytes = source.data
            source_mime = source.mime_type
            source_width = source.width
            source_height = source.height
            input_source = "upload"
        else:
            source_bytes, source_mime = session_service.read_latest_image(session.session_id)
            source_width, source_height = image_dimensions(source_bytes)
            input_source = "session"

        logger.info(
            "generation_request request_id=%s session_id=%s model=%s input_mime=%s input_width=%s input_height=%s input_source=%s",
            request_id,
            session.session_id,
            gemini_service.model,
            source_mime,
            source_width,
            source_height,
            input_source,
        )

        generated_bytes = gemini_service.generate(
            image_bytes=source_bytes,
            mime_type=source_mime,
            user_prompt=clean_prompt,
            request_id=request_id,
        )
        result = session_service.save_generation(
            session.session_id,
            prompt=clean_prompt,
            image_bytes=generated_bytes,
        )
        return JSONResponse(
            {
                "success": True,
                "session_id": session.session_id,
                "generation_id": result.generation_id,
                "image_url": result.image_url,
            }
        )
    except ImageValidationError as exc:
        return failure(str(exc), code=exc.code)
    except SessionError as exc:
        return failure(str(exc), status_code=404 if exc.code == "SESSION_NOT_FOUND" else 400, code=exc.code)
    except MissingApiKeyError:
        return failure("Gemini API key is not configured.", status_code=500, code="MISSING_API_KEY")
    except NoImageReturnedError:
        return failure("Gemini did not return an image.", status_code=502, code="NO_IMAGE_RETURNED")
    except GeminiImageError as exc:
        logger.warning("gemini_generation_failed: %s", exc)
        status_code = _gemini_status_code(exc.code)
        return failure(str(exc), status_code=status_code, code=exc.code)
    except OSError:
        logger.exception("local_storage_failure")
        return failure("The generated image could not be saved.", status_code=500, code="STORAGE_ERROR")
    except Exception:
        logger.exception("generation_failed")
        return failure("The image could not be generated.", status_code=500)


def _gemini_status_code(code: str) -> int:
    if code in {"MISSING_API_KEY", "MODEL_NOT_AVAILABLE"}:
        return 500
    if code in {"API_RATE_LIMIT", "API_QUOTA_EXCEEDED"}:
        return 429
    if code == "API_TIMEOUT":
        return 504
    if code == "NO_IMAGE_RETURNED":
        return 502
    return 502
