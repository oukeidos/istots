from __future__ import annotations

import json
import os
import sys
import threading
from datetime import datetime
from pathlib import Path
from typing import Any

DIAGNOSTICS_ROOT_ENV = "ISTOTS_DIAGNOSTICS_ROOT"
RUNTIME_DIAGNOSTICS_FILENAME = "runtime-diagnostics.jsonl"
_MAX_LOG_BYTES = 1024 * 1024


def diagnostics_state_dir() -> Path:
    configured_root = os.environ.get(DIAGNOSTICS_ROOT_ENV)
    if configured_root:
        root = Path(configured_root).expanduser().resolve()
    elif os.name == "nt":
        local_app_data = os.environ.get("LOCALAPPDATA")
        if local_app_data:
            root = Path(local_app_data).expanduser().resolve() / "istots" / "managed"
        else:
            root = (Path.home() / "AppData" / "Local" / "istots" / "managed").resolve()
    elif sys.platform == "darwin":
        root = (Path.home() / "Library" / "Application Support" / "istots" / "managed").resolve()
    else:
        root = (Path.home() / ".local" / "share" / "istots" / "managed").resolve()
    state_dir = root / "state"
    state_dir.mkdir(parents=True, exist_ok=True)
    return state_dir


def diagnostics_log_path() -> Path:
    return diagnostics_state_dir() / RUNTIME_DIAGNOSTICS_FILENAME


def append_runtime_diagnostic_event(event: str, /, **fields: Any) -> Path | None:
    try:
        path = diagnostics_log_path()
        _rotate_if_needed(path)
        payload = {
            "timestamp": datetime.now().astimezone().isoformat(timespec="seconds"),
            "event": event,
            "pid": os.getpid(),
            "thread": threading.current_thread().name,
        }
        for key, value in fields.items():
            payload[key] = _json_safe(value)
        with path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(payload, ensure_ascii=False, sort_keys=True))
            handle.write("\n")
        return path
    except Exception:
        return None


def _rotate_if_needed(path: Path) -> None:
    if not path.exists():
        return
    if path.stat().st_size < _MAX_LOG_BYTES:
        return
    archived = path.with_suffix(path.suffix + ".1")
    if archived.exists():
        archived.unlink()
    path.replace(archived)


def _json_safe(value: Any) -> Any:
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, dict):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [_json_safe(item) for item in value]
    return value
