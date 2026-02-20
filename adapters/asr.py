from __future__ import annotations

from fastapi import UploadFile

from config import SETTINGS

_FUNASR_MODEL = None


def _load_funasr_model(model_name: str):
    try:
        from funasr import AutoModel  # lazy import
    except ImportError as exc:
        raise NotImplementedError("FunASR is not installed. Install with 'pip install funasr'.") from exc

    return AutoModel(
        model=model_name,
        trust_remote_code=True,
        remote_code="./model.py",
        device=SETTINGS.funasr_device,
    )


def _transcribe_funasr(model_name: str, audio_path: str) -> str:
    global _FUNASR_MODEL
    if _FUNASR_MODEL is None:
        _FUNASR_MODEL = _load_funasr_model(model_name)

    results = _FUNASR_MODEL.generate(input=audio_path)
    if isinstance(results, list) and results:
        return results[0].get("text", "")
    if isinstance(results, dict):
        return results.get("text", "")
    return ""


async def transcribe(file: UploadFile, model: str | None, language: str | None) -> str:
    model_name = model or SETTINGS.asr_model
    model_name = SETTINGS.model_aliases.get(model_name, model_name)

    data = await file.read()
    if not data:
        return ""

    import tempfile

    suffix = ".wav"
    if file.filename and "." in file.filename:
        suffix = f".{file.filename.rsplit('.', 1)[-1]}"

    with tempfile.NamedTemporaryFile(suffix=suffix, delete=True) as tmp:
        tmp.write(data)
        tmp.flush()
        return _transcribe_funasr(model_name, tmp.name)


def preload(model_name: str | None = None) -> None:
    target = model_name or SETTINGS.asr_model
    target = SETTINGS.model_aliases.get(target, target)
    global _FUNASR_MODEL
    if _FUNASR_MODEL is None:
        _FUNASR_MODEL = _load_funasr_model(target)
