from __future__ import annotations

from io import BytesIO
import subprocess
from typing import Iterable

import numpy as np

from config import SETTINGS

_MODEL = None
_SAMPLE_RATE: int = 24000  # updated on model load

# Maps lang codes in voice config to Qwen3-TTS language names
_LANG_MAP = {
    "zh": "Chinese",
    "en": "English",
    "ja": "Japanese",
    "ko": "Korean",
    "de": "German",
    "fr": "French",
    "ru": "Russian",
    "pt": "Portuguese",
    "es": "Spanish",
    "it": "Italian",
}


def _load_model(model_name: str):
    import torch
    from qwen_tts import Qwen3TTSModel  # lazy import

    device = "cuda" if torch.cuda.is_available() else "cpu"
    kwargs = {
        "device_map": device,
        "dtype": torch.bfloat16,
    }
    return Qwen3TTSModel.from_pretrained(model_name, **kwargs)


def _speaker_name(voice: str) -> str:
    """Convert voice key to Qwen3-TTS speaker name, e.g. 'uncle_fu' -> 'Uncle Fu'."""
    return voice.replace("_", " ").title()


def _voice_language(voice: str | None) -> str:
    if not voice:
        return "Chinese"
    voice_map = SETTINGS.load_voice_map()
    lang_code = voice_map.get(voice, {}).get("lang", "zh")
    return _LANG_MAP.get(lang_code, "Chinese")


def _generate_audio(model, text: str, voice: str | None, payload: dict | None = None) -> tuple[np.ndarray, int]:
    """Generate audio using Qwen3-TTS and return (audio_array, sample_rate)."""
    # Voice cloning mode
    if payload and payload.get("prompt_wav_path"):
        wavs, sr = model.generate_voice_clone(
            text=text,
            language=_voice_language(voice),
            ref_audio=payload["prompt_wav_path"],
            ref_text=payload.get("prompt_text", ""),
        )
    else:
        speaker = _speaker_name(voice) if voice else None
        language = _voice_language(voice)
        kwargs = {"text": text, "language": language}
        if speaker:
            kwargs["speaker"] = speaker
        wavs, sr = model.generate_custom_voice(**kwargs)

    audio = np.array(wavs[0], dtype=np.float32) if wavs else np.zeros(0, dtype=np.float32)
    return audio, sr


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


def _encode_wav_full(audio: np.ndarray, sample_rate: int) -> bytes:
    buffer = BytesIO()
    import wave

    with wave.open(buffer, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(_pcm16_bytes(audio))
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
    global _MODEL
    if _MODEL is None:
        _MODEL = _load_model(model_name)


def _validate_voice(voice: str | None, payload: dict | None = None) -> str | None:
    """Validate voice, fallback to default if not found."""
    if payload and payload.get("prompt_wav_path"):
        return voice  # voice cloning: voice is optional, used only for language detection
    if not voice:
        return SETTINGS.default_voice()
    voice_map = SETTINGS.load_voice_map()
    if voice not in voice_map:
        return SETTINGS.default_voice()
    return voice


async def synthesize(payload: dict) -> bytes:
    model_name = SETTINGS.tts_model
    text = payload.get("input") or ""
    voice = _validate_voice(payload.get("voice"), payload)
    response_format = payload.get("response_format", "wav")

    if not text:
        return b""

    if len(text) > SETTINGS.tts_max_input_chars:
        raise ValueError(f"input exceeds {SETTINGS.tts_max_input_chars} characters")

    _ensure_model(model_name)

    audio, sample_rate = _generate_audio(_MODEL, text, voice, payload)
    wav_bytes = _encode_wav_full(audio, sample_rate)

    if response_format == "mp3":
        return _wav_to_mp3(wav_bytes)
    elif response_format == "pcm":
        return _pcm16_bytes(audio)
    return wav_bytes


async def synthesize_stream(payload: dict):
    model_name = SETTINGS.tts_model
    text = payload.get("input") or ""
    voice = _validate_voice(payload.get("voice"), payload)

    if not text:
        yield b""
        return

    if len(text) > SETTINGS.tts_max_input_chars:
        raise ValueError(f"input exceeds {SETTINGS.tts_max_input_chars} characters")

    _ensure_model(model_name)

    # qwen-tts generates the full audio at once; stream it in fixed-size chunks
    audio, sample_rate = _generate_audio(_MODEL, text, voice, payload)
    pcm = _pcm16_bytes(audio)
    yield _wav_header(sample_rate, channels=1, sample_width=2, data_size=len(pcm))
    chunk_size = 4096
    for i in range(0, len(pcm), chunk_size):
        yield pcm[i : i + chunk_size]


def preload(model_name: str | None = None) -> None:
    target = model_name or SETTINGS.tts_model
    target = SETTINGS.model_aliases.get(target, target)
    _ensure_model(target)
