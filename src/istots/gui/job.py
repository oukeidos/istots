"""Run one conversion off the Qt event loop."""

from __future__ import annotations

from pathlib import Path
import threading

from PySide6.QtCore import QThread, Signal

from istots.app.convert import (
    ConvertProgressEvent,
    ConvertRequest,
    ConvertResult,
    execute_convert_plan,
    plan_convert_request,
)
from istots.pipeline import ConversionCancelledError


def suggest_output(source: Path) -> Path:
    candidate = source.with_suffix(".srt")
    number = 1
    while candidate.exists() or candidate.is_symlink():
        number += 1
        candidate = source.with_name(f"{source.stem} ({number}).srt")
    return candidate


def validate_output(output: Path) -> None:
    if output.suffix.lower() != ".srt":
        raise ValueError("Choose a file with the .srt extension.")
    if output.is_symlink() or output.exists():
        raise FileExistsError("This output already exists. Choose a new SRT name.")
    if not output.parent.is_dir():
        raise ValueError("Choose an existing output folder.")


class Conversion(QThread):
    progress = Signal(object)

    def __init__(self, request: ConvertRequest) -> None:
        super().__init__()
        self.request = request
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
        except Exception as exc:
            self.error = str(exc) or type(exc).__name__
