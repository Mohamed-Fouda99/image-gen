from __future__ import annotations

import base64
import io
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
from PIL import Image

import main
from services.gemini_image_service import (
    GeminiImageService,
    MissingApiKeyError,
    NoImageReturnedError,
    _find_valid_image_part,
)
from services.session_service import SessionService


class FakeGeminiService:
    def __init__(self) -> None:
        self.calls: list[dict] = []

    @property
    def model(self) -> str:
        return "fake-image-model"

    def generate(self, *, image_bytes: bytes, mime_type: str, user_prompt: str, request_id: str = "") -> bytes:
        self.calls.append(
            {
                "image_bytes": image_bytes,
                "mime_type": mime_type,
                "user_prompt": user_prompt,
                "request_id": request_id,
            }
        )
        color = (40 + len(self.calls), 120, 100)
        return make_png(color=color)


class NoImageGeminiService(FakeGeminiService):
    def generate(self, *, image_bytes: bytes, mime_type: str, user_prompt: str, request_id: str = "") -> bytes:
        self.calls.append(
            {
                "image_bytes": image_bytes,
                "mime_type": mime_type,
                "user_prompt": user_prompt,
                "request_id": request_id,
            }
        )
        raise NoImageReturnedError()


class FakeUpload:
    def __init__(self, data: bytes) -> None:
        self._file = io.BytesIO(data)

    async def read(self, size: int = -1) -> bytes:
        return self._file.read(size)


def make_jpeg(color: tuple[int, int, int] = (200, 190, 170), size: tuple[int, int] = (96, 72)) -> bytes:
    image = Image.new("RGB", size, color=color)
    buffer = io.BytesIO()
    image.save(buffer, format="JPEG")
    return buffer.getvalue()


def make_png(color: tuple[int, int, int] = (80, 120, 100), size: tuple[int, int] = (64, 48)) -> bytes:
    image = Image.new("RGB", size, color=color)
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    return buffer.getvalue()


def make_upload(data: bytes) -> FakeUpload:
    return FakeUpload(data)


def decode_response(response) -> dict:
    return json.loads(response.body.decode("utf-8"))


def configure_test_services(monkeypatch, tmp_path: Path, gemini=None) -> tuple[SessionService, FakeGeminiService]:
    session_service = SessionService(tmp_path / "sessions", tmp_path / "outputs")
    session_service.sessions_dir.mkdir(parents=True)
    session_service.outputs_dir.mkdir(parents=True)
    gemini_service = gemini or FakeGeminiService()
    monkeypatch.setattr(main, "session_service", session_service)
    monkeypatch.setattr(main, "gemini_service", gemini_service)
    return session_service, gemini_service


@pytest.mark.anyio
async def test_get_index() -> None:
    response = await main.index()
    assert response.status_code == 200
    assert "Gemini Interior Editor" in response.body.decode("utf-8")


@pytest.mark.anyio
async def test_successful_first_request_creates_session_and_metadata(monkeypatch, tmp_path: Path) -> None:
    session_service, gemini_service = configure_test_services(monkeypatch, tmp_path)

    response = await main.generate(
        session_id=None,
        prompt="Warm modern living room",
        image=make_upload(make_jpeg()),
    )

    assert response.status_code == 200
    payload = decode_response(response)
    assert payload["success"] is True
    assert payload["session_id"]
    assert payload["generation_id"]
    assert payload["image_url"] == f"/outputs/{payload['session_id']}/{payload['generation_id']}.png"
    assert len(gemini_service.calls) == 1
    assert gemini_service.calls[0]["mime_type"] == "image/jpeg"

    session_dir = session_service.sessions_dir / payload["session_id"]
    output_path = session_service.outputs_dir / payload["session_id"] / f"{payload['generation_id']}.png"
    metadata = json.loads((session_dir / "metadata.json").read_text(encoding="utf-8"))
    assert metadata["latest_image"] == "generation_1.png"
    assert len(metadata["generations"]) == 1
    assert metadata["generations"][0]["generation_id"] == payload["generation_id"]
    assert metadata["generations"][0]["prompt"] == "Warm modern living room"
    assert (session_dir / "original.jpg").exists()
    assert (session_dir / "generation_1.png").exists()
    assert output_path.exists()


@pytest.mark.anyio
async def test_first_request_without_image_returns_missing_image(monkeypatch, tmp_path: Path) -> None:
    configure_test_services(monkeypatch, tmp_path)

    response = await main.generate(session_id=None, prompt="Make it modern", image=None)

    assert response.status_code == 400
    payload = decode_response(response)
    assert payload["success"] is False
    assert payload["error"]["code"] == "MISSING_IMAGE"


@pytest.mark.anyio
async def test_invalid_image_is_rejected(monkeypatch, tmp_path: Path) -> None:
    configure_test_services(monkeypatch, tmp_path)

    response = await main.generate(session_id=None, prompt="Make it modern", image=make_upload(b"not an image"))

    assert response.status_code == 400
    payload = decode_response(response)
    assert payload["success"] is False
    assert payload["error"]["code"] == "INVALID_IMAGE"


@pytest.mark.anyio
async def test_missing_prompt_is_rejected(monkeypatch, tmp_path: Path) -> None:
    _, gemini_service = configure_test_services(monkeypatch, tmp_path)

    response = await main.generate(session_id=None, prompt="  ", image=make_upload(make_jpeg()))

    assert response.status_code == 400
    payload = decode_response(response)
    assert payload["success"] is False
    assert payload["error"]["code"] == "MISSING_PROMPT"
    assert len(gemini_service.calls) == 0


@pytest.mark.anyio
async def test_invalid_session_id_is_rejected(monkeypatch, tmp_path: Path) -> None:
    configure_test_services(monkeypatch, tmp_path)

    response = await main.generate(session_id="../bad", prompt="Make it modern")

    assert response.status_code == 400
    payload = decode_response(response)
    assert payload["success"] is False
    assert payload["error"]["code"] == "INVALID_SESSION_ID"


@pytest.mark.anyio
async def test_follow_up_request_uses_latest_image_and_updates_metadata(monkeypatch, tmp_path: Path) -> None:
    session_service, gemini_service = configure_test_services(monkeypatch, tmp_path)

    first = await main.generate(
        session_id=None,
        prompt="Warm modern living room",
        image=make_upload(make_jpeg()),
    )
    first_payload = decode_response(first)
    session_id = first_payload["session_id"]
    first_generation_bytes = (session_service.sessions_dir / session_id / "generation_1.png").read_bytes()

    second = await main.generate(
        session_id=session_id,
        prompt="Make the sofa darker",
        image=None,
    )

    assert second.status_code == 200
    second_payload = decode_response(second)
    assert second_payload["session_id"] == session_id
    assert second_payload["generation_id"] != first_payload["generation_id"]
    assert len(gemini_service.calls) == 2
    assert gemini_service.calls[1]["image_bytes"] == first_generation_bytes
    assert gemini_service.calls[1]["mime_type"] == "image/png"

    metadata = json.loads((session_service.sessions_dir / session_id / "metadata.json").read_text(encoding="utf-8"))
    assert metadata["latest_image"] == "generation_2.png"
    assert [item["filename"] for item in metadata["generations"]] == ["generation_1.png", "generation_2.png"]


@pytest.mark.anyio
async def test_each_generation_calls_gemini_once(monkeypatch, tmp_path: Path) -> None:
    _, gemini_service = configure_test_services(monkeypatch, tmp_path)

    first = await main.generate(session_id=None, prompt="Modern", image=make_upload(make_jpeg()))
    session_id = decode_response(first)["session_id"]
    await main.generate(session_id=session_id, prompt="Warmer", image=None)

    assert len(gemini_service.calls) == 2


def test_valid_image_is_extracted_from_response_parts() -> None:
    encoded_image = base64.b64encode(make_jpeg()).decode("ascii")
    response = SimpleNamespace(
        candidates=[
            SimpleNamespace(
                content=SimpleNamespace(
                    parts=[
                        SimpleNamespace(text="ignored"),
                        SimpleNamespace(inline_data=SimpleNamespace(mime_type="text/plain", data="ignored")),
                        SimpleNamespace(inline_data=SimpleNamespace(mime_type="image/jpeg", data=encoded_image)),
                    ]
                )
            )
        ]
    )

    extracted = _find_valid_image_part(response)

    assert extracted is not None
    with Image.open(io.BytesIO(extracted)) as image:
        assert image.format == "PNG"


@pytest.mark.anyio
async def test_no_image_returned_uses_clean_error(monkeypatch, tmp_path: Path) -> None:
    _, gemini_service = configure_test_services(monkeypatch, tmp_path, gemini=NoImageGeminiService())

    response = await main.generate(session_id=None, prompt="Modern", image=make_upload(make_jpeg()))

    assert response.status_code == 502
    payload = decode_response(response)
    assert payload["success"] is False
    assert payload["error"]["code"] == "NO_IMAGE_RETURNED"
    assert len(gemini_service.calls) == 1


def test_missing_api_key_is_checked_only_on_generate_call() -> None:
    service = GeminiImageService(api_key="", model="test-model", timeout_seconds=1)

    with pytest.raises(MissingApiKeyError):
        service.generate(image_bytes=make_jpeg(), mime_type="image/jpeg", user_prompt="Modern")
