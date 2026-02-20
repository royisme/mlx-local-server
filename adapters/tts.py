from __future__ import annotations

from io import BytesIO
import subprocess
from typing import Iterable

import numpy as np

from config import SETTINGS

_MODEL = None
_SAMPLE_RATE: int = 24000  # updated on model load


def _load_model(model_name: str):
    from mlx_audio.tts.utils import load_model  # lazy import

    return load_model(model_name)


def _iter_audio_chunks(model, text: str, voice: str | None, speed: float = 1.0) -> Iterable[np.ndarray]:
    kwargs = {"text": text, "speed": speed}
    if voice:
        kwargs["voice"] = voice
    try:
        results = model.generate(**kwargs)
    except TypeError:
        kwargs.pop("voice", None)
        results = model.generate(**kwargs)
    for item in results:
        audio = getattr(item, "audio", item)
        yield _to_numpy(audio)


def _to_numpy(audio) -> np.ndarray:
    if hasattr(audio, "to_numpy"):
        arr = audio.to_numpy()
    elif hasattr(audio, "tolist"):
        arr = np.array(audio.tolist(), dtype=np.float32)
    else:
        arr = np.array(audio, dtype=np.float32)
    return arr.astype(np.float32, copy=False)


def _pcm16_bytes(audio: np.ndarray) -> bytes:
    audio = np.clip(audio, -1.0, 1.0)
    pcm = (audio * 32767.0).astype(np.int16)
    return pcm.tobytes()


def _wav_header(sample_rate: int, channels: int, sample_width: int, data_size: int) -> bytes:
    import struct

    byte_rate = sample_rate * channels * sample_width
    block_align = channels * sample_width
    riff_size = 36 + data_size
    return struct.pack(
        "<4sI4s4sIHHIIHH4sI",
        b"RIFF",
        riff_size & 0xFFFFFFFF,
        b"WAVE",
        b"fmt ",
        16,
        1,
        channels,
        sample_rate,
        byte_rate,
        block_align,
        sample_width * 8,
        b"data",
        data_size & 0xFFFFFFFF,
    )


def _encode_wav_full(audio_chunks: Iterable[np.ndarray]) -> bytes:
    buffer = BytesIO()
    import wave

    with wave.open(buffer, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(_SAMPLE_RATE)
        for chunk in audio_chunks:
            wf.writeframes(_pcm16_bytes(chunk))
    return buffer.getvalue()


def _wav_to_mp3(wav_bytes: bytes) -> bytes:
    proc = subprocess.run(
        ["ffmpeg", "-y", "-f", "wav", "-i", "pipe:0", "-f", "mp3", "-q:a", "2", "pipe:1"],
        input=wav_bytes,
        capture_output=True,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"ffmpeg failed: {proc.stderr.decode()}")
    return proc.stdout


def _ensure_model(model_name: str):
    global _MODEL, _SAMPLE_RATE
    if _MODEL is None:
        _MODEL = _load_model(model_name)
        _SAMPLE_RATE = getattr(_MODEL, "sample_rate", 24000)


async def synthesize(payload: dict) -> bytes:
    model_name = payload.get("model") or SETTINGS.tts_model
    model_name = SETTINGS.model_aliases.get(model_name, model_name)
    text = payload.get("input") or ""
    voice = payload.get("voice") or SETTINGS.tts_voice
    speed = float(payload.get("speed") or SETTINGS.tts_speed)
    response_format = payload.get("response_format", "wav")

    if not text:
        return b""

    if len(text) > SETTINGS.tts_max_input_chars:
        raise ValueError(f"input exceeds {SETTINGS.tts_max_input_chars} characters")

    _ensure_model(model_name)

    audio_chunks = _iter_audio_chunks(_MODEL, text, voice, speed)
    wav_bytes = _encode_wav_full(audio_chunks)

    if response_format == "mp3":
        return _wav_to_mp3(wav_bytes)
    elif response_format == "pcm":
        import wave
        buf = BytesIO(wav_bytes)
        with wave.open(buf) as wf:
            return wf.readframes(wf.getnframes())
    return wav_bytes


async def synthesize_stream(payload: dict):
    model_name = payload.get("model") or SETTINGS.tts_model
    model_name = SETTINGS.model_aliases.get(model_name, model_name)
    text = payload.get("input") or ""
    voice = payload.get("voice") or SETTINGS.tts_voice
    speed = float(payload.get("speed") or SETTINGS.tts_speed)

    if not text:
        yield b""
        return

    if len(text) > SETTINGS.tts_max_input_chars:
        raise ValueError(f"input exceeds {SETTINGS.tts_max_input_chars} characters")

    _ensure_model(model_name)

    yield _wav_header(_SAMPLE_RATE, channels=1, sample_width=2, data_size=0xFFFFFFFF)
    for chunk in _iter_audio_chunks(_MODEL, text, voice, speed):
        yield _pcm16_bytes(chunk)


def preload(model_name: str | None = None) -> None:
    target = model_name or SETTINGS.tts_model
    target = SETTINGS.model_aliases.get(target, target)
    _ensure_model(target)
