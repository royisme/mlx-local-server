# VoiceServer

Local MLX-based OpenAI-style voice service.

## Quick start

```bash
uv venv
uv pip install -e ".[dev]"
```

## Run (foreground)

```bash
.venv/bin/uvicorn app:app --host 127.0.0.1 --port 8000
```

## Run (daemon, start/stop/restart)

Install the launch agent once:

```bash
scripts/voiceserverctl install
```

Common commands:

```bash
scripts/voiceserverctl start
scripts/voiceserverctl stop
scripts/voiceserverctl restart
scripts/voiceserverctl status
```

Notes:
- Models are loaded once per server process and kept in memory.
- `VOICESERVER_PRELOAD=1` loads ASR/TTS models at startup to avoid first-request latency.
- Restarting the process will reload models.

## Configuration (.env)

Copy `.env.example` to `.env` and edit as needed:

```bash
cp .env.example .env
```

Supported keys:
- `VOICESERVER_HOST`, `VOICESERVER_PORT`, `VOICESERVER_PRELOAD`
- `VOICESERVER_ASR_MODEL`, `VOICESERVER_TTS_MODEL`
- `VOICESERVER_FUNASR_MODEL`, `VOICESERVER_FUNASR_DEVICE`

## API examples

ASR (MLX, default):

```bash
curl -s -X POST http://127.0.0.1:8000/v1/audio/transcriptions \\
  -F file=@sample.wav
```

ASR (FunASR backend):

```bash
curl -s -X POST http://127.0.0.1:8000/v1/audio/transcriptions \\
  -F file=@sample.wav \\
  -F model=fun-asr-nano-2512
```

TTS (non-streaming):

```bash
curl -s -X POST http://127.0.0.1:8000/v1/audio/speech \\
  -H "Content-Type: application/json" \\
  -d '{"input":"hello","stream":false}' > out.wav
```

TTS (streaming):

```bash
curl -s -X POST http://127.0.0.1:8000/v1/audio/speech \\
  -H "Content-Type: application/json" \\
  -d '{"input":"hello","stream":true}' > out.wav
```

Model download with progress:

```bash
curl -N -X POST http://127.0.0.1:8000/v1/models/download \\
  -H "Content-Type: application/json" \\
  -d '{"model":"qwen3-asr-0.6b"}'
```
