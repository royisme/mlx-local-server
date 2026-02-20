from __future__ import annotations

from dataclasses import dataclass, field
import json
import os
from pathlib import Path

# Load .env if present (does nothing if file missing or python-dotenv not installed)
try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass


_CUSTOMVOICE_SPEAKERS: dict[str, dict] = {
    "serena":   {"name": "苏瑶 Serena",   "lang": "zh"},
    "uncle_fu": {"name": "福伯 Uncle Fu", "lang": "zh"},
    "vivian":   {"name": "十三 Vivian",   "lang": "zh"},
    "aiden":    {"name": "艾登 Aiden",    "lang": "en"},
    "ryan":     {"name": "甜茶 Ryan",     "lang": "en"},
    "ono_anna": {"name": "小野杏 Ono Anna", "lang": "ja"},
    "sohee":    {"name": "素熙 Sohee",    "lang": "ko"},
    "dylan":    {"name": "晓东 Dylan",    "lang": "zh"},
    "eric":     {"name": "程川 Eric",     "lang": "zh"},
}


@dataclass(frozen=True)
class Settings:
    cache_dir: Path = Path(os.getenv("VOICESERVER_CACHE_DIR", ".cache/models"))
    asr_model: str = os.getenv("VOICESERVER_ASR_MODEL", "FunAudioLLM/Fun-ASR-Nano-2512")
    tts_model: str = os.getenv("VOICESERVER_TTS_MODEL", "Qwen/Qwen3-TTS-12Hz-0.6B-CustomVoice")
    tts_voice: str = os.getenv("VOICESERVER_TTS_VOICE", "uncle_fu")
    tts_speed: float = float(os.getenv("VOICESERVER_TTS_SPEED", "1.2"))
    funasr_model: str = os.getenv("VOICESERVER_FUNASR_MODEL", "FunAudioLLM/Fun-ASR-Nano-2512")
    tts_max_input_chars: int = int(os.getenv("VOICESERVER_TTS_MAX_CHARS", "500"))
    api_key: str | None = os.getenv("VOICESERVER_API_KEY") or None
    sample_rate: int = 24000
    supported_languages: tuple[str, ...] = ("auto",)
    funasr_device: str = os.getenv("VOICESERVER_FUNASR_DEVICE", "cuda")

    model_aliases: dict[str, str] = None

    def __post_init__(self):
        object.__setattr__(
            self,
            "model_aliases",
            {
                "qwen3-asr-0.6b": self.asr_model,
                "qwen3-tts-customvoice-0.6b": self.tts_model,
                "qwen3-tts-base-0.6b": "Qwen/Qwen3-TTS-12Hz-0.6B-Base",
                "qwen3-tts-0.6b": self.tts_model,
                "fun-asr-nano-2512": self.funasr_model,
            },
        )

    def load_voice_map(self) -> dict[str, dict]:
        path = Path("voices.json")
        if path.exists():
            with open(path, encoding="utf-8") as f:
                return json.load(f)
        # Default: return CustomVoice built-in speakers
        return _CUSTOMVOICE_SPEAKERS

    def default_voice(self) -> str:
        """Return the first voice as default."""
        voice_map = self.load_voice_map()
        return next(iter(voice_map.keys()))


SETTINGS = Settings()
