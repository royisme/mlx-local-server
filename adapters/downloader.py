from __future__ import annotations

import json
import queue
import threading
from pathlib import Path
from typing import Iterable

from huggingface_hub import snapshot_download

from config import SETTINGS


def _resolve_repo(model: str) -> str:
    return SETTINGS.model_aliases.get(model, model)


def _sse_event(data: dict) -> bytes:
    return f"data: {json.dumps(data)}\n\n".encode("utf-8")


def _progress_tqdm_factory(event_queue: "queue.Queue[dict]"):
    class Progress:
        def __init__(self, *args, **kwargs):
            self.total = kwargs.get("total")
            self.n = 0
            event_queue.put({"event": "start", "total": self.total})

        def update(self, n=1):
            self.n += n
            event_queue.put({"event": "progress", "n": self.n, "total": self.total})

        def close(self):
            event_queue.put({"event": "close", "n": self.n, "total": self.total})

    return Progress


def _download_worker(repo_id: str, local_dir: Path, event_queue: "queue.Queue[dict]"):
    try:
        snapshot_download(
            repo_id=repo_id,
            local_dir=str(local_dir),
            local_dir_use_symlinks=False,
            tqdm_class=_progress_tqdm_factory(event_queue),
        )
        event_queue.put({"event": "done"})
    except Exception as exc:  # noqa: BLE001
        event_queue.put({"event": "error", "message": str(exc)})


def _stream_events(event_queue: "queue.Queue[dict]") -> Iterable[bytes]:
    while True:
        event = event_queue.get()
        yield _sse_event(event)
        if event.get("event") in ("done", "error"):
            break


async def download_with_progress(payload: dict):
    model = payload.get("model")
    if not model:
        event_queue: "queue.Queue[dict]" = queue.Queue()
        event_queue.put({"event": "error", "message": "missing model"})
        return _stream_events(event_queue)

    repo_id = _resolve_repo(model)
    SETTINGS.cache_dir.mkdir(parents=True, exist_ok=True)
    local_dir = SETTINGS.cache_dir / repo_id.replace("/", "__")
    local_dir.mkdir(parents=True, exist_ok=True)

    event_queue: "queue.Queue[dict]" = queue.Queue()
    thread = threading.Thread(target=_download_worker, args=(repo_id, local_dir, event_queue), daemon=True)
    thread.start()
    return _stream_events(event_queue)
