"""Run one conversion off the Qt event loop."""

from __future__ import annotations

from dataclasses import replace
import errno
from pathlib import Path
import threading

from PySide6.QtCore import QThread, Signal

from istots.app.convert import (
    ConvertProgressEvent,
    ConvertRequest,
    ConvertResult,
    convert_result_from_pipeline,
    execute_convert_plan,
    plan_convert_request,
)
from istots.pipeline import ConversionCancelledError, PendingSrt, SrtSaveError
from istots.srt_writer import write_srt


def suggest_output(source: Path) -> Path:
    stem = source.stem
    number = 1
    while True:
        suffix = ".srt" if number == 1 else f" ({number}).srt"
        candidate = source.with_name(stem + suffix)
        try:
            candidate.lstat()  # A dangling symlink also occupies the name.
        except FileNotFoundError:
            return candidate
        except OSError as exc:
            too_long = exc.errno == errno.ENAMETOOLONG or getattr(exc, "winerror", None) == 206
            if not too_long or len(stem) <= 1:
                raise
            stem = stem[:-1]
            continue
        number += 1


def validate_output(output: Path) -> None:
    if output.suffix.lower() != ".srt":
        raise ValueError("Choose a file with the .srt extension.")
    if output.is_symlink() or output.exists():
        raise FileExistsError("This output already exists. Choose a new SRT name.")
    if not output.parent.is_dir():
        raise FileNotFoundError("Choose an existing output folder.")


class Conversion(QThread):
    progress = Signal(object)

    def __init__(self, request: ConvertRequest, pending: PendingSrt | None = None) -> None:
        super().__init__()
        self.request = request
        self.pending = pending
        self.cancel = threading.Event()
        self.result: ConvertResult | None = None
        self.error = ""

    def _report(self, event: ConvertProgressEvent) -> None:
        # A conversion can take hours. Check again after OCR, before publishing.
        if event.phase == "write_started":
            validate_output(self.request.output_srt)
        self.progress.emit(event)

    def run(self) -> None:
        try:
            validate_output(self.request.output_srt)
            if self.pending is not None:
                write_srt(self.pending.entries, self.request.output_srt)
                self.result = convert_result_from_pipeline(
                    replace(self.pending.result, output_srt=self.request.output_srt)
                )
                self.pending = None
                return
            plan = plan_convert_request(self.request)
            if plan.existing_output_artifacts:
                raise FileExistsError("Choose a new SRT name.")
            self.result = execute_convert_plan(
                plan,
                verbose=False,
                progress_callback=self._report,
                cancel_event=self.cancel,
            )
        except ConversionCancelledError:
            pass
        except SrtSaveError as exc:
            self.pending = exc.pending
            self.error = str(exc)
        except Exception as exc:
            self.error = str(exc) or type(exc).__name__
