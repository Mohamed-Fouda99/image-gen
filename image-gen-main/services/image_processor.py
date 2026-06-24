from __future__ import annotations

import io
import warnings
from dataclasses import dataclass

from fastapi import UploadFile
from PIL import Image, ImageOps, UnidentifiedImageError

SUPPORTED_FORMATS = {"JPEG", "PNG", "WEBP"}


class ImageValidationError(ValueError):
    def __init__(self, message: str, code: str = "INVALID_IMAGE") -> None:
        super().__init__(message)
        self.code = code


@dataclass(frozen=True)
class ProcessedImage:
    data: bytes
    mime_type: str
    width: int
    height: int


async def read_upload_limited(upload: UploadFile, max_upload_mb: int) -> bytes:
    limit = max_upload_mb * 1024 * 1024
    chunks: list[bytes] = []
    total = 0
    while True:
        chunk = await upload.read(1024 * 1024)
        if not chunk:
            break
        total += len(chunk)
        if total > limit:
            raise ImageValidationError(f"The image must be {max_upload_mb} MB or smaller.", "IMAGE_TOO_LARGE")
        chunks.append(chunk)
    return b"".join(chunks)


def validate_and_prepare_image(
    raw_bytes: bytes,
    *,
    max_dimension: int = 1280,
    max_upload_mb: int = 20,
) -> ProcessedImage:
    if not raw_bytes:
        raise ImageValidationError("The uploaded image is empty.", "INVALID_IMAGE")
    if len(raw_bytes) > max_upload_mb * 1024 * 1024:
        raise ImageValidationError(f"The image must be {max_upload_mb} MB or smaller.", "IMAGE_TOO_LARGE")

    try:
        image = _load_image(raw_bytes)
    except ImageValidationError:
        raise
    except (Image.DecompressionBombError, Image.DecompressionBombWarning) as exc:
        raise ImageValidationError("The image dimensions are too large.", "IMAGE_TOO_LARGE") from exc
    except (UnidentifiedImageError, OSError, ValueError) as exc:
        raise ImageValidationError("Please upload a valid JPG, PNG, or WEBP image.", "INVALID_IMAGE") from exc

    image.thumbnail((max_dimension, max_dimension), Image.Resampling.LANCZOS)
    buffer = io.BytesIO()
    image.save(buffer, format="JPEG", quality=92, optimize=True)
    return ProcessedImage(
        data=buffer.getvalue(),
        mime_type="image/jpeg",
        width=image.width,
        height=image.height,
    )


def normalize_generated_png(raw_bytes: bytes) -> bytes:
    if not raw_bytes:
        raise ImageValidationError("Gemini returned an empty image.", "NO_IMAGE_RETURNED")
    try:
        image = _load_image(raw_bytes)
    except ImageValidationError:
        raise
    except (Image.DecompressionBombError, Image.DecompressionBombWarning) as exc:
        raise ImageValidationError("Gemini returned an image with dimensions that are too large.", "INVALID_IMAGE") from exc
    except (UnidentifiedImageError, OSError, ValueError) as exc:
        raise ImageValidationError("Gemini returned an invalid image.", "INVALID_IMAGE") from exc

    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    return buffer.getvalue()


def _load_image(raw_bytes: bytes) -> Image.Image:
    with warnings.catch_warnings():
        warnings.simplefilter("error", Image.DecompressionBombWarning)
        with Image.open(io.BytesIO(raw_bytes)) as source:
            source.verify()
        with Image.open(io.BytesIO(raw_bytes)) as source:
            if source.format not in SUPPORTED_FORMATS:
                raise ImageValidationError("Supported image formats are JPG, JPEG, PNG, and WEBP.", "UNSUPPORTED_IMAGE_TYPE")
            image = ImageOps.exif_transpose(source)
            if image.width * image.height > 80_000_000:
                raise ImageValidationError("The image dimensions are too large.", "IMAGE_TOO_LARGE")
            if image.mode in {"RGBA", "LA"}:
                alpha = image.getchannel("A")
                background = Image.new("RGB", image.size, "white")
                background.paste(image, mask=alpha)
                image = background
            elif image.mode != "RGB":
                image = image.convert("RGB")
            return image.copy()


def image_dimensions(raw_bytes: bytes) -> tuple[int, int]:
    image = _load_image(raw_bytes)
    return image.width, image.height
