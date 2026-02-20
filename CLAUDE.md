# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

VoiceServer is a local MLX-based OpenAI-compatible voice service providing ASR (speech-to-text) and TTS (text-to-speech) endpoints. It runs on Apple Silicon using MLX for inference and exposes a FastAPI server with OpenAI-style API routes.

## Commands

```bash
# Setup
uv venv
uv pip install -e ".[dev]"

# Run server (foreground)
.venv/bin/uvicorn app:app --host 127.0.0.1 --port 8000

# Run tests
.venv/bin/pytest tests/

# Run a single test
.venv/bin/pytest tests/test_app.py::test_health

# Daemon management (macOS launchd)
scripts/voiceserverctl install   # one-time setup
scripts/voiceserverctl start|stop|restart|status

# Install optional FunASR backend
uv pip install -e ".[funasr]"
```

## Architecture

**No package structure** — source files live at the repo root and `adapters/` directory. The app module path is just `app:app`. Tests add the repo root to `sys.path` manually.

**Lazy model loading** — MLX and FunASR models are loaded on first request and cached in module-level globals (`_MODEL`, `_FUNASR_MODEL`). Optional eager loading via `VOICESERVER_PRELOAD=1` env var triggers loading at startup.

**Key modules:**
- `app.py` — FastAPI application with all route definitions
- `config.py` — `Settings` dataclass (frozen) with env-var-driven config and model aliases
- `adapters/asr.py` — ASR logic with two backends: MLX (mlx-audio) and FunASR (optional)
- `adapters/tts.py` — TTS with streaming and non-streaming WAV output, manual WAV header construction for streaming
- `adapters/downloader.py` — HuggingFace model download with SSE progress via background thread + queue

**Model aliasing** — Short names like `qwen3-asr-0.6b` map to full HuggingFace repo IDs via `SETTINGS.model_aliases`. Adapters resolve aliases before loading.

**ASR backend selection** — Determined by model name prefix: names starting with `funaudiollm/` route to FunASR, everything else uses MLX.

## Configuration

All config via environment variables (or `.env` file): `VOICESERVER_HOST`, `VOICESERVER_PORT`, `VOICESERVER_PRELOAD`, `VOICESERVER_ASR_MODEL`, `VOICESERVER_TTS_MODEL`, `VOICESERVER_FUNASR_MODEL`, `VOICESERVER_FUNASR_DEVICE`, `VOICESERVER_CACHE_DIR`.

## Testing

Tests use `monkeypatch` to stub adapter functions, avoiding real model loading. All tests can run without MLX hardware.
