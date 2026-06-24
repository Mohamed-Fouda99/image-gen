from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

BASE_DIR = Path(__file__).resolve().parent


def _env_int(name: str, default: int) -> int:
    try:
        return int(os.getenv(name, str(default)))
    except ValueError:
        return default


@dataclass(frozen=True)
class Settings:
    gemini_api_key: str = os.getenv("GEMINI_API_KEY", "")
    gemini_image_model: str = os.getenv("GEMINI_IMAGE_MODEL", "gemini-2.5-flash-image-preview")
    max_image_dimension: int = _env_int("MAX_IMAGE_DIMENSION", 1280)
    max_upload_mb: int = _env_int("MAX_UPLOAD_MB", 20)
    request_timeout_seconds: int = _env_int("REQUEST_TIMEOUT_SECONDS", 180)
    max_prompt_chars: int = _env_int("MAX_PROMPT_CHARS", 1000)
    sessions_dir: Path = BASE_DIR / "sessions"
    outputs_dir: Path = BASE_DIR / "outputs"
    templates_dir: Path = BASE_DIR / "templates"
    static_dir: Path = BASE_DIR / "static"

    def ensure_directories(self) -> None:
        for path in (self.sessions_dir, self.outputs_dir, self.templates_dir, self.static_dir):
            path.mkdir(parents=True, exist_ok=True)


settings = Settings()
