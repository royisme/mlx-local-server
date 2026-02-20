from __future__ import annotations

from fastapi import FastAPI, File, HTTPException, Query, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, StreamingResponse
from fastapi.responses import Response
import os

from adapters import asr, downloader, tts

app = FastAPI(title="VoiceServer", version="0.1.0")

# CORS — 允许来源通过环境变量配置，默认仅限 Tailscale 本地开发
_cors_origins = os.getenv("VOICESERVER_CORS_ORIGINS", "").split(",")
_cors_origins = [o.strip() for o in _cors_origins if o.strip()]
if _cors_origins:
    app.add_middleware(
        CORSMiddleware,
        allow_origins=_cors_origins,
        allow_methods=["GET", "POST", "OPTIONS"],
        allow_headers=["Authorization", "Content-Type"],
    )

# ---------------------------------------------------------------------------
# Error code mapping
# ---------------------------------------------------------------------------

_STATUS_TO_CODE = {
    400: "invalid_request",
    401: "unauthorized",
    403: "forbidden",
    429: "rate_limit_exceeded",
    500: "internal_error",
    501: "not_implemented",
    502: "bad_gateway",
    504: "timeout",
}


@app.exception_handler(HTTPException)
async def http_exception_handler(request: Request, exc: HTTPException):
    code = _STATUS_TO_CODE.get(exc.status_code, "error")
    return JSONResponse(
        status_code=exc.status_code,
        content={"error": {"code": code, "message": str(exc.detail), "details": {}}},
    )


# ---------------------------------------------------------------------------
# Bearer auth dependency
# ---------------------------------------------------------------------------

def _check_auth(request: Request) -> None:
    from config import SETTINGS

    if not SETTINGS.api_key:
        return
    auth_header = request.headers.get("Authorization", "")
    if not auth_header.startswith("Bearer "):
        raise HTTPException(status_code=401, detail="missing Bearer token")
    token = auth_header[len("Bearer "):]
    if token != SETTINGS.api_key:
        raise HTTPException(status_code=403, detail="invalid Bearer token")


# ---------------------------------------------------------------------------
# Startup
# ---------------------------------------------------------------------------

@app.on_event("startup")
def preload_models() -> None:
    flag = os.getenv("VOICESERVER_PRELOAD", "0").lower() in {"1", "true", "yes"}
    if not flag:
        return
    from config import SETTINGS

    asr.preload(SETTINGS.asr_model)
    tts.preload(SETTINGS.tts_model)


# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------

@app.get("/health")
@app.get("/v1/health")
def health() -> dict:
    from config import SETTINGS
    voice_map = SETTINGS.load_voice_map()
    return {
        "status": "ok",
        "model": SETTINGS.tts_model.split("/")[-1],
        "voice": SETTINGS.tts_voice,
        "speed": SETTINGS.tts_speed,
        "voices": len(voice_map),
        "model_loaded": tts._MODEL is not None,
    }


@app.get("/v1/models")
def models_list(request: Request):
    _check_auth(request)
    from config import SETTINGS

    data = [
        {"id": alias, "object": "model", "owned_by": "local"}
        for alias in SETTINGS.model_aliases.keys()
    ]
    return JSONResponse({"object": "list", "data": data})


@app.get("/v1/audio/voices")
def voices_list(request: Request, lang: str | None = Query(default=None)):
    _check_auth(request)
    from config import SETTINGS

    voice_map = SETTINGS.load_voice_map()
    voices = [
        {"id": vid, "name": cfg.get("name", vid.capitalize()), "lang": cfg.get("lang", "zh")}
        for vid, cfg in voice_map.items()
        if lang is None or cfg.get("lang", "zh") == lang
    ]
    return JSONResponse({"voices": voices})


@app.get("/v1/audio/languages")
def languages() -> dict:
    from config import SETTINGS

    return {"languages": list(SETTINGS.supported_languages)}


@app.post("/v1/audio/transcriptions")
async def transcriptions(request: Request, file: UploadFile = File(...), model: str | None = None, language: str | None = None):
    _check_auth(request)
    if file is None:
        raise HTTPException(status_code=400, detail="missing file")
    try:
        text = await asr.transcribe(file=file, model=model, language=language)
    except NotImplementedError as exc:
        raise HTTPException(status_code=501, detail=str(exc)) from exc
    return JSONResponse({"text": text})


@app.post("/v1/audio/speech")
async def speech(request: Request, payload: dict):
    _check_auth(request)

    # Validate input early — trim whitespace, reject blank
    text = (payload.get("input") or "").strip()
    if not text:
        raise HTTPException(status_code=400, detail="input is required and must not be empty")

    response_format = payload.get("response_format", "mp3")
    stream_flag = bool(payload.get("stream", False))
    payload = {**payload, "input": text, "response_format": response_format}

    _MEDIA_TYPES = {
        "mp3": "audio/mpeg",
        "wav": "audio/wav",
        "pcm": "audio/pcm",
    }
    media_type = _MEDIA_TYPES.get(response_format, "audio/wav")

    try:
        # PCM goes through synthesize() which returns raw frames (no RIFF header)
        # Streaming WAV goes through synthesize_stream() which emits RIFF header + frames
        if stream_flag:
            stream = tts.synthesize_stream(payload)
            return StreamingResponse(stream, media_type="audio/wav")
        audio = await tts.synthesize(payload)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except NotImplementedError as exc:
        raise HTTPException(status_code=501, detail=str(exc)) from exc

    headers = {}
    if response_format == "pcm":
        from config import SETTINGS
        headers = {
            "x-sample-rate": str(tts._SAMPLE_RATE),
            "x-channels": "1",
            "x-sample-format": "s16le",
        }
    return Response(content=audio, media_type=media_type, headers=headers)


@app.post("/v1/models/download")
async def models_download(request: Request, payload: dict):
    _check_auth(request)
    try:
        stream = downloader.download_with_progress(payload)
    except NotImplementedError as exc:
        raise HTTPException(status_code=501, detail=str(exc)) from exc
    return StreamingResponse(stream, media_type="text/event-stream")
