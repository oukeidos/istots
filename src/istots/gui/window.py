from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from time import monotonic

from PySide6.QtCore import QSize, Qt, QTimer, QUrl, Slot
from PySide6.QtGui import (
    QColor,
    QDesktopServices,
    QFontMetrics,
    QIcon,
    QKeySequence,
    QPalette,
    QShortcut,
)
from PySide6.QtWidgets import (
    QApplication,
    QFileDialog,
    QHBoxLayout,
    QLabel,
    QMenu,
    QMessageBox,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from istots.app.convert import ConvertProgressEstimator, ConvertProgressEvent
from istots.pipeline import PendingSrt

from .art import DARK, LIGHT, Orbit, icon
from .job import Conversion, suggest_output, validate_output
from .settings import Options, Settings, stylesheet


def _clock(seconds: float) -> str:
    minutes, seconds = divmod(int(seconds), 60)
    return f"{minutes:02d}:{seconds:02d}"


def _row() -> QHBoxLayout:
    row = QHBoxLayout()
    row.setSpacing(8)
    return row


class Converter(QWidget):
    def __init__(self) -> None:
        super().__init__()
        self.setObjectName("home")
        self.setAttribute(Qt.WA_StyledBackground)
        self.setWindowTitle("IStoTS")
        QApplication.setWindowIcon(QIcon(str(Path(__file__).with_name("istots.svg"))))
        self.setFixedSize(372, 412)
        self.setAcceptDrops(True)
        self.setFocusPolicy(Qt.ClickFocus)
        self.options = Options()
        self.source: Path | None = None
        self.output: Path | None = None
        self.job: Conversion | None = None
        self.pending: PendingSrt | None = None
        self.closing = False
        self.timer = QTimer(self, interval=500)
        self.timer.timeout.connect(self._tick)

        body = QVBoxLayout(self)
        body.setContentsMargins(22, 16, 22, 16)
        body.setSpacing(0)
        head = _row()
        self.mark = QLabel()
        self.mark.setPixmap(self.windowIcon().pixmap(QSize(22, 22), self.devicePixelRatioF()))
        head.addWidget(self.mark)
        head.addWidget(QLabel("IStoTS", objectName="brand"))
        head.addStretch()
        self.clear = QPushButton("Clear", clicked=self.reset)
        self.gear = QPushButton(objectName="gear", clicked=self._settings)
        self.gear.setAccessibleName("Settings")
        self.gear.setToolTip("Settings  Ctrl+,")
        self.gear.setFixedSize(34, 34)
        self.gear.setIconSize(QSize(20, 20))
        head.addWidget(self.clear)
        head.addWidget(self.gear)
        body.addLayout(head)

        body.addStretch()
        self.orbit = Orbit()
        self.orbit.clicked.connect(self.browse)
        body.addWidget(self.orbit, alignment=Qt.AlignHCenter)
        body.addSpacing(2)
        self.title = QLabel(objectName="title", alignment=Qt.AlignCenter)
        self.title.setTextFormat(Qt.PlainText)
        body.addWidget(self.title)
        body.addSpacing(2)
        self.sub = QPushButton(objectName="sub", clicked=self._subtitle_action)
        self.sub.setFixedHeight(30)
        body.addWidget(self.sub, alignment=Qt.AlignHCenter)
        body.addStretch()
        self.rule = QWidget(objectName="rule")
        self.rule.setFixedHeight(1)
        body.addWidget(self.rule)
        body.addSpacing(14)
        foot = _row()
        self.mode = QPushButton(clicked=self._quick_menu)
        self.mode.setLayoutDirection(Qt.RightToLeft)
        self.mode.setIconSize(QSize(14, 14))
        self.mode.setFixedHeight(38)
        self.elapsed = QLabel(objectName="muted")
        foot.addWidget(self.mode)
        foot.addWidget(self.elapsed)
        foot.addStretch()
        self.route = QWidget()
        route = _row()
        route.setContentsMargins(0, 0, 7, 0)
        self.arrow = QLabel()
        route.addWidget(QLabel("SUP", objectName="format"))
        route.addWidget(self.arrow)
        route.addWidget(QLabel("SRT", objectName="format"))
        self.route.setLayout(route)
        foot.addWidget(self.route)
        self.action = QPushButton(objectName="primary", clicked=self._act)
        self.action.setFixedHeight(38)
        foot.addWidget(self.action)
        body.addLayout(foot)
        for button in self.findChildren(QPushButton):
            button.setCursor(Qt.PointingHandCursor)

        QShortcut(QKeySequence.Open, self, activated=self.browse)
        QShortcut(QKeySequence("Ctrl+,"), self, activated=self._settings)
        QShortcut(QKeySequence("Escape"), self, activated=self.reset)
        QApplication.styleHints().colorSchemeChanged.connect(self._apply_theme)
        self._apply_theme()
        self.reset()
        self.setFocus()

    def _apply_theme(self) -> None:
        dark = self.options.theme == "dark" or (
            self.options.theme == "system"
            and QApplication.styleHints().colorScheme() == Qt.ColorScheme.Dark
        )
        c = DARK if dark else LIGHT
        palette = QApplication.palette()
        for role, value in (
            (QPalette.Base, c.background),
            (QPalette.Window, c.background),
            (QPalette.Text, c.text),
            (QPalette.WindowText, c.text),
            (QPalette.ButtonText, c.text),
            (QPalette.Button, c.surface),
            (QPalette.Accent, c.accent),
            (QPalette.Highlight, c.accent),
            (QPalette.HighlightedText, c.on_accent),
        ):
            palette.setColor(role, QColor(value))
        self.setPalette(palette)
        self.setStyleSheet(stylesheet(c))
        self.gear.setIcon(icon("gear", c.text))
        self.arrow.setPixmap(
            icon("arrow", c.accent).pixmap(QSize(18, 18), self.devicePixelRatioF())
        )
        self.orbit.set_colors(c)
        self._refresh_buttons()

    def _refresh_buttons(self) -> None:
        color = self.orbit.colors.muted
        done = self.orbit.state == "done"
        self.mode.setLayoutDirection(Qt.LeftToRight if done else Qt.RightToLeft)
        self.mode.setText("New file" if done else self.options.label)
        self.mode.setIcon(icon("add" if done else "down", color))
        self.sub.setIcon(icon("folder", color) if self.orbit.state == "ready" else QIcon())

    def _display(self, state: str, title: str, subtitle: str, action: str = "") -> None:
        self.state = state
        self.orbit.display(state)
        self.gear.setEnabled(state != "running")
        self.clear.setVisible(state in ("ready", "failed", "stopped"))
        self._title(title)
        self.title.setCursor(Qt.PointingHandCursor if state == "idle" else Qt.ArrowCursor)
        self._subtitle(subtitle)
        self.sub.setToolTip("")
        self.sub.setEnabled(state in ("idle", "ready", "failed"))
        self.route.setVisible(state == "idle")
        self.mode.setVisible(state != "running")
        self._refresh_buttons()
        self.elapsed.setVisible(state == "running")
        self.action.setVisible(bool(action))
        self.action.setEnabled(True)
        self.action.setText(action)
        self.setAcceptDrops(state != "running")

    def _title(self, text: str) -> None:
        self.title.setText(
            QFontMetrics(self.title.font()).elidedText(text, Qt.ElideMiddle, self.width() - 48)
        )
        self.title.setToolTip(text)

    def _subtitle(self, text: str) -> None:
        detail = QFontMetrics(self.sub.font()).elidedText(text, Qt.ElideMiddle, self.width() - 80)
        self.sub.setText(detail.replace("&", "&&"))

    def reset(self) -> None:
        if self.job is not None:
            return
        self.pending = None
        self.source = self.output = None
        self._display("idle", "Drop a SUP file", "or click to browse")

    def _quick_menu(self) -> None:
        if self.state == "done":
            self.reset()
            return
        menu = QMenu(self)
        for value, label in (("default", "Standard OCR"), ("fast", "Fast OCR")):
            item = menu.addAction(label)
            item.setData(value)
            item.setCheckable(True)
            item.setChecked(value == self.options.mode)
        menu.addSeparator()
        settings = menu.addAction("Settings…")
        point = self.mode.mapToGlobal(self.mode.rect().topLeft())
        point.setY(point.y() - menu.sizeHint().height() - 4)
        choice = menu.exec(point)
        if choice == settings:
            self._settings()
        elif choice:
            self.options = replace(self.options, mode=choice.data())
            if self.options.mode == "fast":
                self.options = replace(self.options, corrector="off", japanese=False)
            self.mode.setText(self.options.label)
        menu.deleteLater()

    def _settings(self) -> None:
        if self.job is not None:
            return
        dialog = Settings(self, self.options)
        if dialog.exec():
            self.options = dialog.options()
            self._apply_theme()
        dialog.deleteLater()

    def browse(self) -> None:
        if self.job is not None:
            return
        filename, _ = QFileDialog.getOpenFileName(
            self, "Open subtitles", str(self.source or ""), "Blu-ray subtitles (*.sup *.SUP)"
        )
        if filename:
            self.select_file(Path(filename))

    def select_file(self, path: Path) -> None:
        if self.job is not None:
            return
        try:
            path = path.expanduser().absolute()
            if path.suffix.lower() != ".sup" or not path.is_file():
                self._message("Choose one local .sup file.")
                return
            output = suggest_output(path)
        except (ValueError, OSError, RuntimeError) as exc:
            self._message(f"Could not select this file. Check the name and folder.\n{exc}")
            return
        self.source, self.output = path, output
        self.pending = None
        self._ready()

    def _ready(self) -> None:
        self._display("ready", self.source.name, f"Save as  {self.output.name}", "Convert")
        self.sub.setToolTip(f"Change destination\n{self.output}")
        self.action.setFocus(Qt.OtherFocusReason)

    def _subtitle_action(self) -> None:
        if self.state == "idle":
            self.browse()
        elif self.state == "failed":
            self._message(self.error)
        elif self.state == "ready":
            self._choose_output()

    def _choose_output(self) -> None:
        filename, _ = QFileDialog.getSaveFileName(
            self,
            "Save subtitles as",
            str(self.output),
            "SubRip subtitles (*.srt)",
            options=QFileDialog.DontConfirmOverwrite,
        )
        if not filename:
            return
        try:
            path = Path(filename)
            if not path.suffix:
                path = path.with_suffix(".srt")
            validate_output(path)
        except (ValueError, OSError) as exc:
            self._message(str(exc))
            return
        self.output = path
        if self.pending is None:
            self._ready()
            return
        # Retry only the file operation, even if settings have since changed.
        self._display("running", "Saving SRT", self.output.name)
        self.job = Conversion(self.options.request(self.source, path), self.pending)
        self.job.finished.connect(self._finished)
        self.timer.start()
        self.job.start()

    def _message(self, text: str) -> None:
        box = QMessageBox(self)
        box.setTextFormat(Qt.PlainText)
        box.setText(text)
        box.exec()
        box.deleteLater()

    def dragEnterEvent(self, event) -> None:
        urls = event.mimeData().urls()
        if (
            self.job is None
            and len(urls) == 1
            and urls[0].isLocalFile()
            and urls[0].toLocalFile().lower().endswith(".sup")
        ):
            self.orbit.dropping = True
            self.orbit.update()
            event.acceptProposedAction()

    def dragLeaveEvent(self, event) -> None:
        self.orbit.dropping = False
        self.orbit.update()

    def dropEvent(self, event) -> None:
        self.dragLeaveEvent(event)
        urls = event.mimeData().urls()
        if self.job is None and len(urls) == 1 and urls[0].isLocalFile():
            self.select_file(Path(urls[0].toLocalFile()))
            event.acceptProposedAction()

    def _act(self) -> None:
        if self.state == "running":
            self._stop()
        elif self.state == "done":
            if not QDesktopServices.openUrl(QUrl.fromLocalFile(str(self.output.parent))):
                self._message(f"Open the output folder manually.\n{self.output.parent}")
        elif self.state == "failed" and self.pending is not None:
            self._choose_output()
        elif self.state in ("failed", "stopped"):
            self._ready()
        elif self.state == "ready":
            self._start()

    def _start(self) -> None:
        try:
            validate_output(self.output)
            self.estimator = ConvertProgressEstimator(
                input_sup=self.source,
                ocr_mode=self.options.mode,
                enable_furigana_mask=self.options.furigana,
            )
        except (ValueError, OSError) as exc:
            self._message(str(exc))
            return
        if self.options.corrector == "gemini":
            confirm = QMessageBox.question(
                self,
                "Use Gemini?",
                "Send selected subtitle images to Google Gemini for correction? "
                "API charges may apply.",
                QMessageBox.Yes | QMessageBox.Cancel,
                QMessageBox.Cancel,
            )
            if confirm != QMessageBox.Yes:
                return
        request = self.options.request(self.source, self.output)
        self.started = monotonic()
        self._display("running", "Preparing subtitles", self.source.name, "Cancel")
        self.elapsed.setText("00:00 elapsed")
        self.job = Conversion(request)
        self.job.progress.connect(self._progress)
        self.job.finished.connect(self._finished)
        self.timer.start()
        self.job.start()

    @Slot(object)
    def _progress(self, event: ConvertProgressEvent) -> None:
        if self.job is None or self.job.cancel.is_set():
            return
        if event.phase == "write_started":
            self.action.setEnabled(False)
        self.estimator.record(event)
        snap = self.estimator.snapshot()
        reading = event.phase.startswith("ocr")
        self.orbit.fraction = snap.ocr_fraction if reading else None
        phase = {
            "backend_loading": "Loading OCR model",
            "backend_ready": "Reading subtitles",
            "detecting": "Checking for errors",
            "correcting": "Correcting subtitles",
            "write_started": "Saving SRT",
            "finished": "Saving SRT",
        }.get(event.phase, "Preparing subtitles")
        self._title("Reading subtitles" if reading else phase)
        if reading and snap.ocr_fraction == 1:
            self._title("Finishing OCR")
            self.orbit.fraction = None
            self._subtitle(f"{snap.detail} rows")
        elif reading and snap.detail:
            detail = f"{snap.detail} rows"
            if (
                self.options.corrector == "off"
                and (snap.eta_sec or 0) >= 1
                and event.phase == "ocr_progress"
            ):
                detail += f"   ·   About {_clock(snap.eta_sec)} left"
            self._subtitle(detail)
        else:
            self._subtitle(self.source.name)

    def _tick(self) -> None:
        self.elapsed.setText(f"{_clock(monotonic() - self.started)} elapsed")

    def _stop(self) -> None:
        self.job.cancel.set()
        self.action.setEnabled(False)
        self._title("Stopping…")
        self.orbit.fraction = None
        self.sub.setText("Waiting for the current step to finish")

    @Slot()
    def _finished(self) -> None:
        self.timer.stop()
        job, self.job = self.job, None
        job.deleteLater()
        if self.closing:
            self.close()
            return
        self.pending = job.pending
        if job.error:
            self.error = job.error
            if self.pending is not None:
                self._display("failed", "Could not save SRT", "View error details", "Save as…")
            else:
                self._display("failed", "Conversion failed", "View error details", "Go back")
        elif job.result is None:
            self._display("stopped", "Conversion stopped", "No SRT saved", "Go back")
        else:
            result = job.result
            detail = f"{result.written_count} cues   ·   {_clock(monotonic() - self.started)}"
            if result.correction_fallback_count:
                detail += f"   ·   {result.correction_fallback_count} uncorrected"
            if result.ruby_unresolved_count:
                detail += f"   ·   Check {result.ruby_unresolved_count} tagged rows"
            self._display("done", self.output.name, detail, "Open folder")
            self.sub.setToolTip(detail)

    def mouseReleaseEvent(self, event) -> None:
        if (
            self.state == "idle"
            and event.button() == Qt.LeftButton
            and self.title.geometry().contains(event.position().toPoint())
        ):
            self.browse()
            return
        super().mouseReleaseEvent(event)

    def keyPressEvent(self, event) -> None:
        if event.key() in (Qt.Key_Return, Qt.Key_Enter):
            focus = self.focusWidget()
            if isinstance(focus, QPushButton) or focus is self.orbit:
                focus.click()
                return
        super().keyPressEvent(event)

    def closeEvent(self, event) -> None:
        if self.job is None:
            event.accept()
            return
        event.ignore()
        self.closing = True
        self._stop()
