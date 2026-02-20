from __future__ import annotations

from fastapi import FastAPI, File, HTTPException, Request, UploadFile
from fastapi.responses import JSONResponse, StreamingResponse
from fastapi.responses import Response
import os

from adapters import asr, downloader, tts

app = FastAPI(title="VoiceServer", version="0.1.0")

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
def health() -> dict:
    return {"status": "ok"}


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
def voices_list(request: Request):
    _check_auth(request)
    from config import SETTINGS

    voice_map = SETTINGS.load_voice_map()
    voices = []
    for vid, cfg in voice_map.items():
        voices.append({
            "id": vid,
            "name": cfg.get("name", vid.capitalize()),
            "lang": cfg.get("lang", "zh"),
        })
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
    response_format = payload.get("response_format", "mp3")
    stream_flag = bool(payload.get("stream", False))
    payload = {**payload, "response_format": response_format}

    _MEDIA_TYPES = {
        "mp3": "audio/mpeg",
        "wav": "audio/wav",
        "pcm": "audio/pcm",
    }
    media_type = _MEDIA_TYPES.get(response_format, "audio/wav")

    try:
        if stream_flag or response_format == "pcm":
            stream = tts.synthesize_stream(payload)
            headers = {}
            if response_format == "pcm":
                from config import SETTINGS
                headers = {
                    "x-sample-rate": str(SETTINGS.sample_rate),
                    "x-channels": "1",
                    "x-sample-format": "s16le",
                }
            return StreamingResponse(stream, media_type=media_type, headers=headers)
        audio = await tts.synthesize(payload)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except NotImplementedError as exc:
        raise HTTPException(status_code=501, detail=str(exc)) from exc
    return Response(content=audio, media_type=media_type)


@app.post("/v1/models/download")
async def models_download(request: Request, payload: dict):
    _check_auth(request)
    try:
        stream = downloader.download_with_progress(payload)
    except NotImplementedError as exc:
        raise HTTPException(status_code=501, detail=str(exc)) from exc
    return StreamingResponse(stream, media_type="text/event-stream")
