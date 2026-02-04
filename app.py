from __future__ import annotations

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import JSONResponse, StreamingResponse
from fastapi.responses import Response
import os

from adapters import asr, downloader, tts

app = FastAPI(title="VoiceServer", version="0.1.0")


@app.on_event("startup")
def preload_models() -> None:
    flag = os.getenv("VOICESERVER_PRELOAD", "0").lower() in {"1", "true", "yes"}
    if not flag:
        return
    from config import SETTINGS

    asr.preload(SETTINGS.asr_model)
    tts.preload(SETTINGS.tts_model)


@app.get("/health")
def health() -> dict:
    return {"status": "ok"}


@app.post("/v1/audio/transcriptions")
async def transcriptions(file: UploadFile = File(...), model: str | None = None, language: str | None = None):
    if file is None:
        raise HTTPException(status_code=400, detail="missing file")
    try:
        text = await asr.transcribe(file=file, model=model, language=language)
    except NotImplementedError as exc:
        raise HTTPException(status_code=501, detail=str(exc)) from exc
    return JSONResponse({"text": text})


@app.get("/v1/audio/languages")
def languages() -> dict:
    from config import SETTINGS

    return {"languages": list(SETTINGS.supported_languages)}


@app.post("/v1/audio/speech")
async def speech(payload: dict):
    try:
        stream_flag = bool(payload.get("stream", False))
        if stream_flag:
            stream = tts.synthesize_stream(payload)
            return StreamingResponse(stream, media_type="audio/wav")
        audio = await tts.synthesize(payload)
    except NotImplementedError as exc:
        raise HTTPException(status_code=501, detail=str(exc)) from exc
    return Response(content=audio, media_type="audio/wav")


@app.post("/v1/models/download")
async def models_download(payload: dict):
    try:
        stream = downloader.download_with_progress(payload)
    except NotImplementedError as exc:
        raise HTTPException(status_code=501, detail=str(exc)) from exc
    return StreamingResponse(stream, media_type="text/event-stream")
