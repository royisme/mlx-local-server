from fastapi.testclient import TestClient

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import app  # noqa: E402


def test_health():
    client = TestClient(app.app)
    resp = client.get("/health")
    assert resp.status_code == 200
    assert resp.json()["status"] == "ok"


def test_languages():
    client = TestClient(app.app)
    resp = client.get("/v1/audio/languages")
    assert resp.status_code == 200
    assert "languages" in resp.json()


def test_transcriptions_monkeypatched(monkeypatch):
    async def fake_transcribe(file, model, language):
        return "hello"

    monkeypatch.setattr(app.asr, "transcribe", fake_transcribe)
    client = TestClient(app.app)
    resp = client.post(
        "/v1/audio/transcriptions",
        files={"file": ("a.wav", b"data")},
    )
    assert resp.status_code == 200
    assert resp.json() == {"text": "hello"}


def test_speech_monkeypatched(monkeypatch):
    async def fake_synthesize(payload):
        return b"wav"

    async def fake_stream(payload):
        yield b"wav"

    monkeypatch.setattr(app.tts, "synthesize", fake_synthesize)
    monkeypatch.setattr(app.tts, "synthesize_stream", fake_stream)
    client = TestClient(app.app)

    resp = client.post("/v1/audio/speech", json={"input": "hi", "stream": False})
    assert resp.status_code == 200
    assert resp.content == b"wav"

    resp_stream = client.post("/v1/audio/speech", json={"input": "hi", "stream": True})
    assert resp_stream.status_code == 200
    assert resp_stream.content.startswith(b"wav")


def test_download_monkeypatched(monkeypatch):
    async def fake_download(payload):
        yield b"data: {\"event\": \"done\"}\n\n"

    monkeypatch.setattr(app.downloader, "download_with_progress", fake_download)
    client = TestClient(app.app)
    resp = client.post("/v1/models/download", json={"model": "qwen3-asr-0.6b"})
    assert resp.status_code == 200
