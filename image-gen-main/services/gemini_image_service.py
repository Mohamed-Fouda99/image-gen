from __future__ import annotations

import base64
import logging
from typing import Any

from google import genai
from google.genai import errors, types

from services.image_processor import ImageValidationError, normalize_generated_png

logger = logging.getLogger(__name__)
SUPPORTED_OUTPUT_MIME_TYPES = {"image/png", "image/jpeg", "image/jpg", "image/webp"}

SYSTEM_PROMPT = """You are an expert residential interior designer and image-editing model.

Edit the supplied room photograph according to the user's request.

The original photograph is the spatial reference.

Preserve:
- The recognizable room geometry.
- Camera angle and perspective.
- Visible doors and windows.
- Structural walls and columns.
- Realistic scale and proportions.

You may creatively change:
- Furniture.
- Furniture arrangement.
- Materials.
- Wall finishes.
- Flooring when requested.
- Ceiling details when requested.
- Lighting.
- Curtains.
- Rugs.
- Decorations.
- Colors.

The result must:
- Look like a real residential interior.
- Follow the user's request.
- Use realistic furniture sizes.
- Maintain practical circulation.
- Have coherent materials and lighting.
- Be visually attractive and professionally designed.

Do not add:
- People.
- Text.
- Logos.
- Watermarks.
- Impossible architecture.
- Floating objects.
- Distorted doors or windows.

Return exactly one edited image.

User request:
{user_prompt}"""


class GeminiImageError(RuntimeError):
    def __init__(self, message: str, code: str = "GENERATION_FAILED") -> None:
        super().__init__(message)
        self.code = code


class MissingApiKeyError(GeminiImageError):
    def __init__(self) -> None:
        super().__init__("GEMINI_API_KEY is missing.", "MISSING_API_KEY")


class NoImageReturnedError(GeminiImageError):
    def __init__(self, message: str = "No image part was returned.") -> None:
        super().__init__(message, "NO_IMAGE_RETURNED")


class GeminiImageService:
    def __init__(self, *, api_key: str, model: str, timeout_seconds: int) -> None:
        self.api_key = api_key
        self.model = model or "gemini-2.5-flash-image-preview"
        self.timeout_seconds = timeout_seconds

    def generate(self, *, image_bytes: bytes, mime_type: str, user_prompt: str, request_id: str = "") -> bytes:
        if not self.api_key:
            raise MissingApiKeyError()

        prompt = SYSTEM_PROMPT.format(user_prompt=user_prompt)
        try:
            client = genai.Client(
                api_key=self.api_key,
                http_options=types.HttpOptions(timeout=self.timeout_seconds * 1000),
            )
            response = client.models.generate_content(
                model=self.model,
                contents=[
                    types.Part.from_bytes(data=image_bytes, mime_type=mime_type),
                    types.Part.from_text(text=prompt),
                ],
                config=types.GenerateContentConfig(
                    candidate_count=1,
                    response_modalities=["IMAGE"],
                ),
            )
        except errors.ClientError as exc:
            error = _client_error_to_generation_error(exc)
            logger.warning(
                "gemini_exception request_id=%s exception_type=%s code=%s message=%s",
                request_id,
                exc.__class__.__name__,
                error.code,
                _safe_error_message(str(exc), self.api_key),
            )
            raise error from exc
        except errors.ServerError as exc:
            logger.warning(
                "gemini_exception request_id=%s exception_type=%s code=GENERATION_FAILED message=%s",
                request_id,
                exc.__class__.__name__,
                _safe_error_message(str(exc), self.api_key),
            )
            raise GeminiImageError("Gemini had a server error.") from exc
        except TimeoutError as exc:
            logger.warning(
                "gemini_exception request_id=%s exception_type=%s code=API_TIMEOUT message=%s",
                request_id,
                exc.__class__.__name__,
                _safe_error_message(str(exc), self.api_key),
            )
            raise GeminiImageError("Gemini timed out.", "API_TIMEOUT") from exc
        except Exception as exc:
            logger.warning(
                "gemini_exception request_id=%s exception_type=%s code=GENERATION_FAILED message=%s",
                request_id,
                exc.__class__.__name__,
                _safe_error_message(str(exc), self.api_key),
            )
            raise GeminiImageError("Gemini request failed.") from exc

        image_bytes = _find_valid_image_part(response)
        logger.info("gemini_response request_id=%s image_part_found=%s", request_id, image_bytes is not None)
        if image_bytes is None:
            raise NoImageReturnedError()
        return image_bytes


def _find_valid_image_part(response: Any) -> bytes | None:
    for candidate in getattr(response, "candidates", []) or []:
        content = getattr(candidate, "content", None)
        for part in getattr(content, "parts", []) or []:
            data = _extract_valid_inline_image(part)
            if data:
                return data
    for part in getattr(response, "parts", []) or []:
        data = _extract_valid_inline_image(part)
        if data:
            return data
    return None


def _extract_valid_inline_image(part: Any) -> bytes | None:
    inline_data = getattr(part, "inline_data", None) or getattr(part, "inlineData", None)
    if inline_data is None:
        return None
    mime_type = getattr(inline_data, "mime_type", "") or getattr(inline_data, "mimeType", "")
    if str(mime_type).lower() not in SUPPORTED_OUTPUT_MIME_TYPES:
        return None
    data = getattr(inline_data, "data", None)
    if isinstance(data, bytes):
        raw = data
    if isinstance(data, str):
        try:
            raw = base64.b64decode(data)
        except ValueError:
            raw = data.encode("latin1")
    elif not isinstance(data, bytes):
        return None
    try:
        return normalize_generated_png(raw)
    except ImageValidationError:
        return None


def _client_error_to_generation_error(exc: errors.ClientError) -> GeminiImageError:
    code = getattr(exc, "code", None)
    message = str(exc).lower()
    status = str(getattr(exc, "status", "")).lower()
    if code == 429 and "quota" in message:
        return GeminiImageError("Gemini API quota is exhausted.", "API_QUOTA_EXCEEDED")
    if code == 429:
        return GeminiImageError("Gemini is rate limited.", "API_RATE_LIMIT")
    if code in {404, 400} and ("model" in message or "not found" in message or "not_found" in status):
        return GeminiImageError("The configured Gemini model is not available.", "MODEL_NOT_AVAILABLE")
    if code in {503, 504}:
        return GeminiImageError("Gemini is temporarily unavailable.", "GENERATION_FAILED")
    return GeminiImageError("Gemini rejected the request.", "GENERATION_FAILED")


def _safe_error_message(message: str, api_key: str) -> str:
    clean = message.replace(api_key, "[REDACTED]") if api_key else message
    return " ".join(clean.split())[:500]
