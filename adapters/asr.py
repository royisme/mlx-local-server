from __future__ import annotations

from fastapi import UploadFile

from config import SETTINGS

_MODEL = None
_FUNASR_MODEL = None


def _load_model(model_name: str):
    from mlx_audio.stt.utils import load_model  # lazy import

    return load_model(model_name)


def _generate_transcription(model, audio_path: str, language: str | None) -> str:
    from mlx_audio.stt.generate import generate_transcription  # lazy import

    kwargs = {
        "model": model,
        "audio_path": audio_path,
        "output_path": None,
        "format": "txt",
        "verbose": False,
    }
    if language:
        kwargs["language"] = language

    try:
        transcription = generate_transcription(**kwargs)
    except TypeError:
        kwargs.pop("language", None)
        transcription = generate_transcription(**kwargs)
    return getattr(transcription, "text", str(transcription))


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
        if _is_funasr(model_name):
            return _transcribe_funasr(model_name, tmp.name)

        global _MODEL
        if _MODEL is None:
            _MODEL = _load_model(model_name)
        return _generate_transcription(_MODEL, tmp.name, language)


def _is_funasr(model_name: str) -> bool:
    return model_name.lower().startswith("funaudiollm/")


def _load_funasr_model(model_name: str):
    try:
        from funasr import AutoModel  # lazy import
    except ImportError as exc:
        raise NotImplementedError("FunASR extra is not installed. Install with 'uv pip install -e \".[funasr]\"'.") from exc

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


def preload(model_name: str | None = None) -> None:
    target = model_name or SETTINGS.asr_model
    target = SETTINGS.model_aliases.get(target, target)
    if _is_funasr(target):
        global _FUNASR_MODEL
        if _FUNASR_MODEL is None:
            _FUNASR_MODEL = _load_funasr_model(target)
        return

    global _MODEL
    if _MODEL is None:
        _MODEL = _load_model(target)
