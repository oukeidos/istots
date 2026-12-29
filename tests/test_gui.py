"""Exercise the optional desktop workflow without a display or a model."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
import threading
from time import monotonic, sleep

import pytest

pytest.importorskip("PySide6")

from PySide6.QtCore import QMimeData, QPoint, QPointF, Qt, QUrl
from PySide6.QtGui import QDragEnterEvent, QDropEvent, QPalette
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QFileDialog, QMessageBox

from istots.app.convert import ConvertProgressEvent, ConvertResult
from istots.gui import job
from istots.gui.settings import Options, Settings
from istots.gui.window import Converter
from istots.pipeline import ConversionCancelledError


def wait_for(condition):
    deadline = monotonic() + 2
    while not condition():
        assert monotonic() < deadline, "GUI did not reach the expected state"
        QApplication.processEvents()
        sleep(0.005)


def drag_event(event_type, data):
    args = (Qt.CopyAction, data, Qt.LeftButton, Qt.NoModifier)
    try:
        return event_type(QPointF(140, 150), *args)
    except TypeError:  # Older Qt versions require an integer drag position.
        return event_type(QPoint(140, 150), *args)


@pytest.fixture(scope="module")
def app():
    application = QApplication.instance() or QApplication(["test", "-platform", "offscreen"])
    application.setStyle("Fusion")
    return application


@pytest.fixture
def window(app):
    view = Converter()
    view.show()
    app.processEvents()
    yield view
    view.close()
    if view.job is not None:
        assert view.job.wait(3000)
    app.processEvents()
    view.deleteLater()


@pytest.fixture
def source(tmp_path: Path) -> Path:
    path = tmp_path / "夜 & day.SUP"
    path.write_bytes(b"PG")
    return path


def test_drop_and_save_as(window, source, monkeypatch):
    data = QMimeData()
    data.setUrls([QUrl.fromLocalFile(str(source))])
    existing = source.with_suffix(".srt")
    existing.write_text("original")
    for event_type in (QDragEnterEvent, QDropEvent):
        event = drag_event(event_type, data)
        QApplication.sendEvent(window, event)
        assert event.isAccepted()
    assert window.state == "ready"
    assert window.output.name == "夜 & day (2).srt"
    assert not window.orbit.dropping
    errors = []
    monkeypatch.setattr(window, "_message", errors.append)
    for bad in (existing, source):
        monkeypatch.setattr(QFileDialog, "getSaveFileName", lambda *a, **kw: (str(bad), ""))
        window.sub.click()
    assert len(errors) == 2
    assert window.output.name == "夜 & day (2).srt"
    assert existing.read_text() == "original"
    other = source.with_name("different")
    monkeypatch.setattr(QFileDialog, "getSaveFileName", lambda *a, **kw: (str(other), ""))
    window.sub.click()
    assert window.output == other.with_suffix(".srt")
    QTest.keyClick(window, Qt.Key_Escape)
    assert window.state == "idle"


def test_reject_multiple_and_invalid_files(window, source, monkeypatch):
    data = QMimeData()
    data.setUrls([QUrl.fromLocalFile(str(source))] * 2)
    event = drag_event(QDragEnterEvent, data)
    QApplication.sendEvent(window, event)
    assert not event.isAccepted()
    errors = []
    monkeypatch.setattr(window, "_message", errors.append)
    window.select_file(source.with_suffix(".srt"))
    window.select_file(source.with_name("missing.sup"))
    assert len(errors) == 2
    assert window.state == "idle"


def test_settings_enforce_supported_combinations(window, source):
    dialog = Settings(window, Options(corrector="qwen-local", japanese=True, furigana=True))
    request = dialog.options().request(source, source.with_suffix(".srt"))
    assert request.corrector == "qwen-local"
    assert request.japanese_detector
    assert request.enable_furigana_mask
    dialog.mode.setCurrentIndex(1)
    assert dialog.options().corrector == "off"
    assert not dialog.options().japanese
    assert not dialog.corrector.isEnabled()
    dialog.mode.setCurrentIndex(0)
    assert dialog.corrector.isEnabled()
    dialog.corrector.setCurrentIndex(2)
    dialog.engine.setCurrentIndex(1)
    assert not dialog.corrector.isEnabled()
    assert not dialog.japanese.isEnabled()
    assert dialog.options().corrector == "off"
    dialog.close()


def test_settings_follow_conversion_order_and_limit_contextual_controls(window, app):
    dialog = Settings(window, Options())
    dialog.show()
    app.processEvents()
    assert dialog.focusWidget() is dialog.mode
    assert not dialog.japanese.isVisible()
    assert not dialog.hint.isVisible()
    dialog.corrector.setCurrentIndex(dialog.corrector.findData("qwen-local"))
    app.processEvents()
    assert dialog.japanese.isVisible()
    assert not dialog.hint.isVisible()
    fields = (
        dialog.mode,
        dialog.engine,
        dialog.furigana,
        dialog.corrector,
        dialog.japanese,
        dialog.overlap,
        dialog.theme,
    )
    for current, following in zip(fields, fields[1:]):
        assert current.geometry().bottom() < following.geometry().top()
        QTest.keyClick(current, Qt.Key_Tab)
        assert dialog.focusWidget() is following

    dialog.corrector.setCurrentIndex(dialog.corrector.findData("gemini"))
    assert dialog.hint.isVisible()
    assert "charges" in dialog.hint.text()
    dialog.mode.setCurrentIndex(dialog.mode.findData("fast"))
    assert not dialog.japanese.isVisible()
    assert "Standard" in dialog.hint.text()
    assert dialog.furigana.isEnabled() and dialog.overlap.isEnabled()
    dialog.close()


def test_cloud_requires_explicit_confirmation(window, source, monkeypatch):
    window.options = Options(corrector="gemini")
    window.select_file(source)
    monkeypatch.setattr(QMessageBox, "question", lambda *args: QMessageBox.Cancel)
    window.action.click()
    assert window.state == "ready"
    assert window.job is None


def test_browse_convert_progress_and_reset(window, source, monkeypatch):
    finish = threading.Event()

    def execute(plan, *, verbose, progress_callback, cancel_event):
        assert not verbose
        assert plan.input_sup == source.resolve()
        assert plan.ocr_mode == "fast"
        progress_callback(ConvertProgressEvent("prepare_completed", 0.1, total_rows=4))
        progress_callback(
            ConvertProgressEvent(
                "ocr_progress",
                1,
                branch_label="non-tall-fast",
                branch_total_rows=4,
                branch_processed_rows=2,
                branch_processed_unique=2,
            )
        )
        assert finish.wait(3)
        plan.output_srt.write_text("output")
        return ConvertResult(plan.output_srt, 4, 3, "cpu")

    monkeypatch.setattr(job, "execute_convert_plan", execute)
    monkeypatch.setattr(QFileDialog, "getOpenFileName", lambda *args: (str(source), ""))
    window.options = Options(mode="fast")
    window.orbit.click()
    QTest.keyClick(window, Qt.Key_Return)
    assert window.state == "running"
    assert not window.acceptDrops()
    worker = window.job
    try:
        wait_for(lambda: window.orbit.fraction is not None)
        assert window.orbit.fraction == 0.5
        assert "2/4 rows" in window.sub.text()
        assert not window.grab().isNull()
        window.reset()
        assert window.job is worker
    finally:
        finish.set()
    wait_for(lambda: window.job is None)
    assert window.state == "done"
    assert "3 cues" in window.sub.text()
    window.mode.click()
    assert window.state == "idle"
    assert window.options.mode == "fast"


@pytest.mark.parametrize("close", [False, True])
def test_cancel_waits_for_worker(window, source, monkeypatch, close):
    def execute(plan, *, cancel_event, **kwargs):
        assert cancel_event.wait(2)
        raise ConversionCancelledError("cancelled by user")

    monkeypatch.setattr(job, "execute_convert_plan", execute)
    window.select_file(source)
    window.action.click()
    if close:
        assert not window.close()
    else:
        window.action.click()
    wait_for(lambda: window.job is None)
    assert not window.output.exists()
    if close:
        assert not window.isVisible()
    else:
        assert window.state == "stopped"
        window.action.click()
        assert window.state == "ready"


def test_late_output_conflict_keeps_existing_file(window, source, monkeypatch):
    def execute(plan, *, progress_callback, **kwargs):
        plan.output_srt.write_text("external output")
        progress_callback(ConvertProgressEvent("write_started", 1))
        raise AssertionError("must stop before writing")

    monkeypatch.setattr(job, "execute_convert_plan", execute)
    window.select_file(source)
    window.action.click()
    wait_for(lambda: window.job is None)
    assert window.state == "failed"
    assert "already exists" in window.error
    assert window.output.read_text() == "external output"


def test_failed_output_suggestion_preserves_the_displayed_selection(window, source, monkeypatch):
    other = source.with_name("other.sup")
    other.touch()
    errors = []
    monkeypatch.setattr(window, "_message", errors.append)
    window.select_file(source)
    before = (window.source, window.output, window.title.text(), window.sub.text())

    def fail(path):
        raise OSError("File name too long")

    monkeypatch.setattr("istots.gui.window.suggest_output", fail)
    window.select_file(other)
    assert errors and "File name too long" in errors[0]
    assert window.state == "ready"
    assert (window.source, window.output, window.title.text(), window.sub.text()) == before


@pytest.mark.parametrize("failure", ["conflict", "sync"])
def test_save_as_reuses_completed_ocr(window, source, monkeypatch, failure):
    from contextlib import nullcontext
    from datetime import timedelta
    from types import SimpleNamespace

    from PIL import Image

    from istots import atomic_writer, pipeline

    row = pipeline._PreparedOCRInput(
        index=0, raw_index=0, window_id=0, left=0, top=0, right=8, bottom=8,
        start=timedelta(), end=timedelta(seconds=1), image_width=8, image_height=8,
        image_mode="RGB", image=Image.new("RGB", (8, 8)),
    )
    reads = []

    def recognize(image):
        reads.append(image)
        return "read once"

    backend = SimpleNamespace(recognize=recognize, close=lambda: None)
    monkeypatch.setattr(pipeline, "_managed_prepared_ocr_inputs", lambda *a, **kw: nullcontext([row]))
    monkeypatch.setattr(pipeline, "create_ocr_backend", lambda config: backend)
    window.select_file(source)
    target = window.output

    def inject(fd):
        if failure == "conflict":
            target.write_text("concurrent output")
        else:
            raise OSError("Drive offline")

    with monkeypatch.context() as local:
        local.setattr(atomic_writer.os, "fsync", inject)
        window.action.click()
        wait_for(lambda: window.job is None)
    assert window.state == "failed"
    assert window.action.text() == "Save as…"
    if failure == "conflict":
        assert target.read_text() == "concurrent output"
    else:
        assert not target.exists()
    monkeypatch.setattr(QFileDialog, "getSaveFileName", lambda *a, **kw: ("", ""))
    window.action.click()
    assert window.pending is not None
    retry = source.with_name("retry.srt")
    monkeypatch.setattr(QFileDialog, "getSaveFileName", lambda *a, **kw: (str(retry), ""))
    window.action.click()
    wait_for(lambda: window.job is None)
    assert window.state == "done"
    assert window.output == retry and "read once" in retry.read_text()
    assert window.pending is None
    assert len(reads) == 1


def test_empty_file_shows_actionable_error_and_can_return(window, source, monkeypatch):
    source.write_bytes(b"")
    monkeypatch.setattr("istots.pipeline._prepare_inputs_in_subprocess_enabled", lambda *a: False)
    window.select_file(source)
    window.action.click()
    wait_for(lambda: window.job is None)
    assert window.state == "failed"
    assert "No readable subtitles" in window.error
    assert not window.output.exists()
    window.action.click()
    assert window.state == "ready"


def test_numbered_output_fits_when_the_original_name_is_at_the_limit(window, tmp_path):
    original = tmp_path / ("a" * 251 + ".sup")
    try:
        original.touch()
        existing = original.with_suffix(".srt")
        existing.write_text("original")
    except OSError:
        pytest.skip("The filesystem does not allow this input name")
    window.select_file(original)
    assert window.source == original
    assert window.output.name.endswith(" (2).srt")
    job.validate_output(window.output)
    assert existing.read_text() == "original"


def test_both_themes_and_long_file_names(window, tmp_path):
    source = tmp_path / ("very-long-title-" * 12 + ".sup")
    source.touch()
    window.select_file(source)
    for theme in ("dark", "light"):
        window.options = replace(window.options, theme=theme)
        window._apply_theme()
        assert not window.grab().isNull()
        assert window.title.toolTip() == source.name
        assert window.title.text().endswith(".sup")
        assert window.sizeHint().width() <= window.width()


def test_original_icon_and_orange_accent_in_both_themes(window, app):
    for theme in ("light", "dark"):
        window.options = replace(window.options, theme=theme)
        window._apply_theme()
        image = app.windowIcon().pixmap(256, 256).toImage()
        assert not image.isNull()
        assert image.pixelColor(0, 0).alpha() == 0
        assert image.pixelColor(128, 128).name() == "#ffd7a3"
        orange = image.pixelColor(40, 40)
        assert orange.name() == "#eb5f2b"
        assert window.palette().color(QPalette.Highlight) == orange
        assert window.orbit.colors.accent == orange.name()
        assert window.windowIcon().cacheKey() == app.windowIcon().cacheKey()
        assert not window.mark.pixmap().isNull()
