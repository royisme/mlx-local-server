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


# ---------------------------------------------------------------------------
# New tests
# ---------------------------------------------------------------------------

def test_models_list():
    client = TestClient(app.app)
    resp = client.get("/v1/models")
    assert resp.status_code == 200
    body = resp.json()
    assert body["object"] == "list"
    ids = [m["id"] for m in body["data"]]
    assert "voxcpm-1.5" in ids
    assert "qwen3-tts-0.6b" in ids
    assert "qwen3-asr-0.6b" in ids
    for m in body["data"]:
        assert m["owned_by"] == "local"
        assert m["object"] == "model"


def test_voices_list():
    client = TestClient(app.app)
    resp = client.get("/v1/audio/voices")
    assert resp.status_code == 200
    body = resp.json()
    assert "voices" in body
    assert isinstance(body["voices"], list)
    assert len(body["voices"]) >= 1
    voice = body["voices"][0]
    assert "id" in voice
    assert "name" in voice
    assert "lang" in voice


def test_auth_required(monkeypatch):
    import config
    new_settings = config.Settings.__new__(config.Settings)
    object.__setattr__(new_settings, "__dict__", {})
    patched = config.Settings(api_key="secret123")
    monkeypatch.setattr(config, "SETTINGS", patched)
    client = TestClient(app.app)
    resp = client.get("/v1/models")
    assert resp.status_code == 401
    body = resp.json()
    assert body["error"]["code"] == "unauthorized"


def test_auth_valid(monkeypatch):
    import config
    patched = config.Settings(api_key="secret123")
    monkeypatch.setattr(config, "SETTINGS", patched)
    client = TestClient(app.app)
    resp = client.get("/v1/models", headers={"Authorization": "Bearer secret123"})
    assert resp.status_code == 200


def test_auth_wrong_token(monkeypatch):
    import config
    patched = config.Settings(api_key="secret123")
    monkeypatch.setattr(config, "SETTINGS", patched)
    client = TestClient(app.app)
    resp = client.get("/v1/models", headers={"Authorization": "Bearer wrongtoken"})
    assert resp.status_code == 403
    body = resp.json()
    assert body["error"]["code"] == "forbidden"


def test_speech_voxcpm_monkeypatched(monkeypatch):
    import numpy as np
    import adapters.tts as tts_mod

    def fake_load_model(model_name):
        class FakeModel:
            def generate(self, text, **kwargs):
                yield np.zeros(100, dtype=np.float32)
        return FakeModel()

    monkeypatch.setattr(tts_mod, "_load_model", fake_load_model)
    monkeypatch.setattr(tts_mod, "_MODEL", None)

    client = TestClient(app.app)
    resp = client.post(
        "/v1/audio/speech",
        json={"input": "你好", "model": "voxcpm-1.5", "response_format": "wav"},
    )
    assert resp.status_code == 200
    assert resp.headers["content-type"].startswith("audio/wav")
    assert resp.content[:4] == b"RIFF"


def test_speech_response_format_wav(monkeypatch):
    async def fake_synthesize(payload):
        # Return minimal WAV bytes
        import struct, wave
        from io import BytesIO
        buf = BytesIO()
        with wave.open(buf, "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(24000)
            wf.writeframes(b"\x00" * 200)
        return buf.getvalue()

    monkeypatch.setattr(app.tts, "synthesize", fake_synthesize)
    client = TestClient(app.app)
    resp = client.post("/v1/audio/speech", json={"input": "hi", "response_format": "wav"})
    assert resp.status_code == 200
    assert resp.headers["content-type"].startswith("audio/wav")


def test_speech_input_too_long(monkeypatch):
    async def fake_synthesize(payload):
        raise ValueError("input exceeds 10 characters")

    monkeypatch.setattr(app.tts, "synthesize", fake_synthesize)
    client = TestClient(app.app)
    resp = client.post("/v1/audio/speech", json={"input": "这段文本超过了十个字符的限制哦"})
    assert resp.status_code == 400
    body = resp.json()
    assert body["error"]["code"] == "invalid_request"
    assert "10" in body["error"]["message"]


def test_error_format(monkeypatch):
    # Trigger a 501 through the speech endpoint to verify unified error structure
    async def fake_synthesize(payload):
        raise NotImplementedError("backend not installed")

    monkeypatch.setattr(app.tts, "synthesize", fake_synthesize)
    client = TestClient(app.app)
    resp = client.post("/v1/audio/speech", json={"input": "hi"})
    assert resp.status_code == 501
    body = resp.json()
    assert "error" in body
    assert body["error"]["code"] == "not_implemented"
    assert "message" in body["error"]
    assert "details" in body["error"]
