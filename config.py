from __future__ import annotations

from dataclasses import dataclass
import os
from pathlib import Path


@dataclass(frozen=True)
class Settings:
    cache_dir: Path = Path(os.getenv("VOICESERVER_CACHE_DIR", ".cache/models"))
    asr_model: str = os.getenv("VOICESERVER_ASR_MODEL", "mlx-community/Qwen3-ASR-0.6B-6bit")
    tts_model: str = os.getenv("VOICESERVER_TTS_MODEL", "mlx-community/VibeVoice-Realtime-0.5B-6bit")
    funasr_model: str = os.getenv("VOICESERVER_FUNASR_MODEL", "FunAudioLLM/Fun-ASR-Nano-2512")
    sample_rate: int = 24000
    tts_chunk_ms: int = 200
    supported_languages: tuple[str, ...] = ("auto",)
    funasr_device: str = os.getenv("VOICESERVER_FUNASR_DEVICE", "cpu")

    model_aliases: dict[str, str] = None

    def __post_init__(self):
        object.__setattr__(
            self,
            "model_aliases",
            {
                "qwen3-asr-0.6b": self.asr_model,
                "vibevoice-rt-0.5b": self.tts_model,
                "fun-asr-nano-2512": self.funasr_model,
            },
        )


SETTINGS = Settings()
