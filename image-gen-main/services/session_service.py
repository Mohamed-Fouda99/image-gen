from __future__ import annotations

import json
import shutil
import uuid
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

from services.image_processor import normalize_generated_png


class SessionError(ValueError):
    def __init__(self, message: str, code: str = "INVALID_SESSION") -> None:
        super().__init__(message)
        self.code = code


@dataclass(frozen=True)
class SessionHandle:
    session_id: str
    is_new: bool


@dataclass(frozen=True)
class GenerationResult:
    generation_id: str
    filename: str
    image_url: str


class SessionService:
    def __init__(self, sessions_dir: Path, outputs_dir: Path) -> None:
        self.sessions_dir = sessions_dir
        self.outputs_dir = outputs_dir

    def get_or_create_session(self, session_id: str | None) -> SessionHandle:
        if session_id:
            clean_session_id = self._validate_session_id(session_id)
            session_dir = self._session_dir(clean_session_id)
            if not self._metadata_path(clean_session_id).exists():
                raise SessionError("That session could not be found.", "SESSION_NOT_FOUND")
            return SessionHandle(session_id=clean_session_id, is_new=False)

        clean_session_id = str(uuid.uuid4())
        now = _now()
        session_dir = self._session_dir(clean_session_id)
        session_dir.mkdir(parents=True, exist_ok=False)
        self._output_dir(clean_session_id).mkdir(parents=True, exist_ok=True)
        self._write_metadata(
            clean_session_id,
            {
                "session_id": clean_session_id,
                "created_at": now,
                "updated_at": now,
                "latest_image": "",
                "generations": [],
            },
        )
        return SessionHandle(session_id=clean_session_id, is_new=True)

    def save_original(self, session_id: str, image_bytes: bytes) -> Path:
        clean_session_id = self._validate_session_id(session_id)
        path = self._session_dir(clean_session_id) / "original.jpg"
        path.write_bytes(image_bytes)
        metadata = self._read_metadata(clean_session_id)
        metadata["latest_image"] = "original.jpg"
        metadata["updated_at"] = _now()
        self._write_metadata(clean_session_id, metadata)
        return path

    def read_latest_image(self, session_id: str) -> tuple[bytes, str]:
        clean_session_id = self._validate_session_id(session_id)
        metadata = self._read_metadata(clean_session_id)
        latest_image = metadata.get("latest_image")
        if not latest_image:
            raise SessionError("This session does not have an image yet.", "MISSING_IMAGE")
        path = self._resolve_session_file(clean_session_id, latest_image)
        if not path.exists():
            raise SessionError("The latest session image could not be found.", "MISSING_IMAGE")
        return path.read_bytes(), "image/png" if path.suffix.lower() == ".png" else "image/jpeg"

    def save_generation(self, session_id: str, *, prompt: str, image_bytes: bytes) -> GenerationResult:
        clean_session_id = self._validate_session_id(session_id)
        png_bytes = normalize_generated_png(image_bytes)
        metadata = self._read_metadata(clean_session_id)
        generation_id = str(uuid.uuid4())
        generation_number = len(metadata.get("generations", [])) + 1
        filename = f"generation_{generation_number}.png"

        session_path = self._session_dir(clean_session_id) / filename
        session_path.write_bytes(png_bytes)

        output_dir = self._output_dir(clean_session_id)
        output_dir.mkdir(parents=True, exist_ok=True)
        output_path = output_dir / f"{generation_id}.png"
        shutil.copyfile(session_path, output_path)

        now = _now()
        metadata["latest_image"] = filename
        metadata["updated_at"] = now
        metadata.setdefault("generations", []).append(
            {
                "generation_id": generation_id,
                "prompt": prompt,
                "filename": filename,
                "created_at": now,
            }
        )
        self._write_metadata(clean_session_id, metadata)

        return GenerationResult(
            generation_id=generation_id,
            filename=filename,
            image_url=f"/outputs/{clean_session_id}/{generation_id}.png",
        )

    def _validate_session_id(self, session_id: str) -> str:
        try:
            parsed = uuid.UUID(session_id.strip())
        except (AttributeError, ValueError) as exc:
            raise SessionError("The session ID is invalid.", "INVALID_SESSION_ID") from exc
        return str(parsed)

    def _session_dir(self, session_id: str) -> Path:
        path = (self.sessions_dir / session_id).resolve()
        root = self.sessions_dir.resolve()
        if root != path.parent:
            raise SessionError("The session ID is invalid.", "INVALID_SESSION_ID")
        return path

    def _output_dir(self, session_id: str) -> Path:
        path = (self.outputs_dir / session_id).resolve()
        root = self.outputs_dir.resolve()
        if root != path.parent:
            raise SessionError("The session ID is invalid.", "INVALID_SESSION_ID")
        return path

    def _metadata_path(self, session_id: str) -> Path:
        return self._session_dir(session_id) / "metadata.json"

    def _read_metadata(self, session_id: str) -> dict:
        try:
            return json.loads(self._metadata_path(session_id).read_text(encoding="utf-8"))
        except FileNotFoundError as exc:
            raise SessionError("That session could not be found.", "SESSION_NOT_FOUND") from exc
        except json.JSONDecodeError as exc:
            raise SessionError("The session metadata is invalid.", "INVALID_SESSION_ID") from exc

    def _write_metadata(self, session_id: str, metadata: dict) -> None:
        self._metadata_path(session_id).write_text(
            json.dumps(metadata, indent=2),
            encoding="utf-8",
        )

    def _resolve_session_file(self, session_id: str, filename: str) -> Path:
        path = (self._session_dir(session_id) / filename).resolve()
        if self._session_dir(session_id) != path.parent:
            raise SessionError("The session metadata contains an invalid image path.", "INVALID_SESSION_ID")
        return path


def _now() -> str:
    return datetime.now(UTC).isoformat()
