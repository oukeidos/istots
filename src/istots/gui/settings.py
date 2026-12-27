from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDialog,
    QHBoxLayout,
    QLabel,
    QLayout,
    QListView,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from istots import __version__
from istots.app.convert import ConvertRequest

from .art import Colors


@dataclass(frozen=True)
class Options:
    engine: str = "llama-server"
    mode: str = "default"
    corrector: str = "off"
    japanese: bool = False
    furigana: bool = False
    overlap: bool = False
    theme: str = "system"

    @property
    def label(self) -> str:
        if self.corrector == "gemini":
            return "OCR + Gemini"
        if self.corrector == "qwen-local":
            return "OCR + Qwen"
        return "Fast OCR" if self.mode == "fast" else "Standard OCR"

    def request(self, source: Path, output: Path) -> ConvertRequest:
        return ConvertRequest(
            source,
            output,
            engine=self.engine,
            ocr_mode=self.mode,
            corrector=self.corrector,
            japanese_detector=self.japanese,
            enable_furigana_mask=self.furigana,
            srt_policy="overlap" if self.overlap else "safe",
        )


def stylesheet(c: Colors) -> str:
    assets = Path(__file__).parent.as_posix()
    return f"""
        QWidget#home, QDialog, QMenu, QAbstractItemView {{
            background: {c.background}; color: {c.text};
        }}
        QComboBox QAbstractItemView {{
            border: 1px solid {c.line};
            selection-background-color: {c.accent}; selection-color: {c.on_accent};
        }}
        QComboBox QAbstractItemView::item {{ padding: 6px 10px; }}
        QLabel, QPushButton, QCheckBox, QComboBox, QMenu, QAbstractItemView {{
            font-family: "Inter", "Segoe UI", "Helvetica Neue", "Noto Sans";
            font-size: 14px; color: {c.text};
        }}
        QLabel, QPushButton {{ background: transparent; }}
        QLabel#brand {{ font-size: 17px; font-weight: 650; letter-spacing: -0.5px; }}
        QLabel#title {{ font-size: 19px; font-weight: 550; letter-spacing: -0.4px; }}
        QLabel#section {{ font-size: 16px; font-weight: 600; letter-spacing: -0.3px; }}
        QLabel#muted, QPushButton#sub {{ color: {c.muted}; font-size: 13px; }}
        QLabel#format {{ font-size: 12px; font-weight: 600; letter-spacing: 1px; }}
        QWidget#rule {{ background: {c.line}; }}
        QPushButton {{
            border: 1px solid transparent; padding: 6px 10px; border-radius: 9px;
            font-weight: 500;
        }}
        QPushButton#sub {{ padding: 3px; font-weight: 400; }}
        QPushButton#gear {{ padding: 0; }}
        QPushButton:hover, QPushButton:pressed {{
            background: {c.surface}; color: {c.text};
        }}
        QMenu::item:selected {{
            background: {c.accent}; color: {c.on_accent};
        }}
        QPushButton:focus, QComboBox:focus {{ border: 1px solid {c.accent}; }}
        QPushButton#primary {{
            background: {c.accent}; color: {c.on_accent}; font-weight: 600;
            border-radius: 17px; padding: 8px 20px; min-height: 18px;
        }}
        QPushButton#primary:hover {{ background: {c.accent_hover}; }}
        QPushButton#primary:focus {{ border: 2px solid {c.text}; }}
        QPushButton:disabled, QComboBox:disabled, QCheckBox:disabled {{ color: {c.muted}; }}
        QComboBox {{
            padding: 7px 12px; border-radius: 8px; border: 1px solid {c.line};
            background: {c.surface}; combobox-popup: 0;
        }}
        QComboBox::drop-down {{ border: none; width: 34px; }}
        QComboBox::down-arrow {{ image: url("{assets}/chevron.svg"); width: 14px; height: 14px; }}
        QComboBox#theme {{ font-size: 13px; padding: 6px 8px; }}
        QComboBox#theme::drop-down {{ width: 25px; }}
        QCheckBox {{ spacing: 9px; }}
        QCheckBox::indicator {{
            width: 15px; height: 15px; border-radius: 5px;
            border: 1px solid {c.muted}; background: {c.background};
        }}
        QCheckBox::indicator:disabled {{ border-color: {c.line}; }}
        QCheckBox::indicator:checked {{
            border-color: {c.accent}; background: {c.accent}; image: url("{assets}/check.svg");
        }}
        QCheckBox::indicator:focus {{ border-color: {c.accent}; }}
        QMenu {{ border: 1px solid {c.line}; padding: 4px; }}
        QMenu::item {{ padding: 7px 20px; border-radius: 5px; }}
        QMenu::separator {{ height: 1px; margin: 4px; background: {c.line}; }}
    """


def _combo(items: dict[str, str], value: str) -> QComboBox:
    combo = QComboBox()
    combo.setView(QListView())
    for key, label in items.items():
        combo.addItem(label, key)
    combo.setCurrentIndex(combo.findData(value))
    return combo


def _check(text: str, checked: bool) -> QCheckBox:
    box = QCheckBox(text)
    box.setChecked(checked)
    return box


def _field(text: str, combo: QComboBox) -> QHBoxLayout:
    row = QHBoxLayout()
    label = QLabel(text)
    label.setMinimumWidth(132)
    label.setBuddy(combo)
    combo.setAccessibleName(text)
    combo.setMinimumWidth(218)
    row.addWidget(label)
    row.addWidget(combo, 1)
    return row


def _section(body: QVBoxLayout, heading: str) -> QVBoxLayout:
    if body.count():
        body.addWidget(QWidget(objectName="rule", fixedHeight=1))
    group = QVBoxLayout()
    group.setSpacing(12)
    group.addWidget(QLabel(heading, objectName="section"))
    body.addLayout(group)
    return group


class Settings(QDialog):
    def __init__(self, parent: QWidget, options: Options) -> None:
        super().__init__(parent)
        self.setWindowTitle(f"IStoTS {__version__} · Settings")
        body = QVBoxLayout(self)
        body.setSizeConstraint(QLayout.SetFixedSize)
        body.setContentsMargins(26, 24, 26, 18)
        body.setSpacing(18)

        recognition = _section(body, "Text recognition")
        self.mode = _combo({"default": "Standard", "fast": "Fast"}, options.mode)
        self.engine = _combo({"llama-server": "llama-server", "hf": "Hugging Face"}, options.engine)
        self.furigana = _check("Mask furigana before OCR", options.furigana)
        recognition.addLayout(_field("OCR mode", self.mode))
        recognition.addLayout(_field("Engine", self.engine))
        recognition.addWidget(self.furigana)

        correction = _section(body, "Error correction")
        self.corrector = _combo(
            {"off": "Off", "qwen-local": "Qwen4 · Local", "gemini": "Gemini · Cloud"},
            options.corrector,
        )
        correction.addLayout(_field("Model", self.corrector))
        self.japanese = _check("Use the Japanese detector", options.japanese)
        correction.addWidget(self.japanese)
        self.hint = QLabel(objectName="muted", wordWrap=True)
        correction.addWidget(self.hint)

        output = _section(body, "SRT output")
        self.overlap = _check("Allow overlapping cues", options.overlap)
        output.addWidget(self.overlap)
        for combo in (self.mode, self.engine, self.corrector):
            combo.currentIndexChanged.connect(self._refresh)
        self._refresh()

        body.addWidget(QWidget(objectName="rule", fixedHeight=1))
        foot = QHBoxLayout()
        foot.setSpacing(8)
        self.theme = _combo({"system": "System", "light": "Light", "dark": "Dark"}, options.theme)
        self.theme.setObjectName("theme")
        self.theme.setAccessibleName("Theme")
        foot.addWidget(QLabel("Theme", objectName="muted"))
        foot.addWidget(self.theme)
        foot.addStretch()
        cancel = QPushButton("Cancel", clicked=self.reject)
        save = QPushButton("Apply", objectName="primary", clicked=self.accept)
        save.setDefault(True)
        foot.addWidget(cancel)
        foot.addWidget(save)
        body.addLayout(foot)

    def _refresh(self) -> None:
        local_server = self.engine.currentData() == "llama-server"
        self.engine.setToolTip(
            "Prepare local models with istots setup."
            if local_server
            else "Install the hf extra and run istots setup --with-hf-fallback."
        )
        supported = local_server and self.mode.currentData() == "default"
        if not supported:
            self.corrector.setCurrentIndex(0)
        self.corrector.setEnabled(supported)
        correction = self.corrector.currentData()
        self.japanese.setEnabled(correction != "off")
        self.japanese.setVisible(correction != "off")
        self.corrector.setToolTip(
            {
                "qwen-local": "Install Qwen4 with istots setup --with-qwen-corrector.",
                "gemini": "Set your API key with istots auth gemini set.",
            }.get(correction, "")
        )
        if not supported:
            hint = "Correction requires Standard mode with llama-server."
        elif correction == "gemini":
            hint = "Gemini receives selected subtitle images. API charges may apply."
        else:
            hint = ""
        self.hint.setText(hint)
        self.hint.setVisible(bool(hint))

    def options(self) -> Options:
        return Options(
            engine=self.engine.currentData(),
            mode=self.mode.currentData(),
            corrector=self.corrector.currentData(),
            japanese=self.japanese.isEnabled() and self.japanese.isChecked(),
            furigana=self.furigana.isChecked(),
            overlap=self.overlap.isChecked(),
            theme=self.theme.currentData(),
        )
