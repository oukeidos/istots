from __future__ import annotations

import json
import os
import uuid
from contextlib import ExitStack, contextmanager
from pathlib import Path
from typing import Any, Callable, Iterable, Iterator, TextIO


def atomic_write_text_file(
    path: Path,
    write_text: Callable[[TextIO], None],
    *,
    encoding: str = "utf-8",
    newline: str | None = None,
    overwrite: bool = True,
    batch: ExitStack | None = None,
) -> None:
    """With a shared stack, defer publication until all files have synced."""
    staged = _stage_text_file(path, write_text, encoding, newline, overwrite)
    if batch is not None:
        batch.enter_context(staged)
    else:
        with staged:
            pass


@contextmanager
def _stage_text_file(
    path: Path,
    write_text: Callable[[TextIO], None],
    encoding: str,
    newline: str | None,
    overwrite: bool,
) -> Iterator[None]:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp_path = path.with_name(f".istots-{uuid.uuid4().hex}.tmp")
    handle = temp_path.open("x", encoding=encoding, newline=newline)
    try:
        with handle:
            write_text(handle)
            handle.flush()
            os.fsync(handle.fileno())
        yield
        if overwrite:
            temp_path.replace(path)
        elif os.name == "nt":
            # Windows rename fails if the destination exists.
            temp_path.rename(path)
        else:
            # Publishing the complete file and checking for conflicts must be
            # one operation. Never fall back to replace on a link failure.
            os.link(temp_path, path)
    finally:
        temp_path.unlink(missing_ok=True)


def atomic_write_text(
    path: Path,
    text: str,
    *,
    encoding: str = "utf-8",
    newline: str | None = None,
) -> None:
    atomic_write_text_file(
        path,
        lambda handle: handle.write(text),
        encoding=encoding,
        newline=newline,
    )


def atomic_write_json(
    path: Path,
    payload: Any,
    *,
    ensure_ascii: bool = False,
    indent: int | None = None,
    trailing_newline: bool = True,
) -> None:
    text = json.dumps(payload, ensure_ascii=ensure_ascii, indent=indent)
    if trailing_newline:
        text += "\n"
    atomic_write_text(path, text, encoding="utf-8")


def atomic_write_jsonl(
    path: Path,
    rows: Iterable[Any],
    *,
    ensure_ascii: bool = False,
    overwrite: bool = True,
    batch: ExitStack | None = None,
) -> None:
    def write_rows(handle: TextIO) -> None:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=ensure_ascii))
            handle.write("\n")

    atomic_write_text_file(path, write_rows, encoding="utf-8", overwrite=overwrite, batch=batch)
