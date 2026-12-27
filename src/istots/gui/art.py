"""Scalable artwork for the file picker and conversion progress."""

from __future__ import annotations

from dataclasses import dataclass
from math import cos, pi, sin
from time import monotonic

from PySide6.QtCore import QPointF, QRectF, Qt, QTimer
from PySide6.QtGui import QColor, QFont, QIcon, QPainter, QPen, QPixmap, QPainterPath
from PySide6.QtSvg import QSvgRenderer
from PySide6.QtWidgets import QAbstractButton


@dataclass(frozen=True)
class Colors:
    background: str
    text: str
    muted: str
    line: str
    surface: str
    accent: str = "#eb5f2b"
    on_accent: str = "#211711"
    accent_hover: str = "#ff7949"


LIGHT = Colors("#fcfcfb", "#252423", "#6f6c69", "#e3e1de", "#f2f1ef")
DARK = Colors("#1b1b1c", "#f4f3f1", "#b0aeab", "#3e3d3b", "#2b2a29")

_PATHS = {
    "gear": '<path d="M10 2h4l.7 2.5 2 .9 2.3-1.1 2 3.5-1.9 1.9v4.6l1.9 1.9-2 3.5-2.3-1.1'
    ' -2 .9L14 22h-4l-.7-2.5-2-.9L5 19.7l-2-3.5 1.9-1.9V9.7L3 7.8l2-3.5 2.3 1.1 2-.9Z"/>'
    '<circle cx="12" cy="12" r="3.5"/>',
    "down": '<path d="m6 9 6 6 6-6"/>',
    "arrow": '<path d="M3 12h18m-6-6 6 6-6 6"/>',
    "folder": '<path d="M2 7V5a1 1 0 0 1 1-1h6l3 3h9a1 1 0 0 1 1 1v10a2 2 0 0 1-2 2H4'
    'a2 2 0 0 1-2-2ZM2 10h20"/>',
    "add": '<path d="M4 12h16M12 4v16"/>',
}


def icon(name: str, color: str) -> QIcon:
    svg = (
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24" color="{color}" '
        f'fill="none" stroke="{color}" stroke-width="1.8" stroke-linecap="round" '
        f'stroke-linejoin="round">{_PATHS[name]}</svg>'
    )
    image = QPixmap(96, 96)
    image.fill(Qt.transparent)
    with QPainter(image) as painter:
        QSvgRenderer(svg.encode()).render(painter)
    return QIcon(image)


class Orbit(QAbstractButton):
    """The same focal point accepts files, reports progress and shows the outcome."""

    def __init__(self) -> None:
        super().__init__()
        self.setFixedSize(172, 158)
        self.setAttribute(Qt.WA_Hover)
        self.state = "idle"
        self.colors = LIGHT
        self.dropping = False
        self.fraction: float | None = None
        self.animation = QTimer(self, interval=33)
        self.animation.timeout.connect(self.update)

    def set_colors(self, colors: Colors) -> None:
        if colors != self.colors:
            self.colors = colors
            self.update()

    def display(self, state: str) -> None:
        self.state = state
        self.fraction = None
        self.setEnabled(state in ("idle", "ready"))
        self.setAccessibleName("Browse for a SUP file" if self.isEnabled() else state)
        self.setCursor(Qt.PointingHandCursor if self.isEnabled() else Qt.ArrowCursor)
        if state == "running":
            self.animation.start()
        else:
            self.animation.stop()
        self.update()

    def paintEvent(self, event) -> None:
        c = self.colors
        active = self.dropping or (self.isEnabled() and (self.underMouse() or self.hasFocus()))
        with QPainter(self) as p:
            p.setRenderHint(QPainter.Antialiasing)
            p.translate(self.width() / 2, self.height() / 2)
            p.setPen(Qt.NoPen)
            if self.state == "running":
                self._progress(p)
                return

            # Four corners mark the OCR area and respond to a file drag.
            corner = QPainterPath(QPointF(-64, -28))
            corner.lineTo(-64, -38)
            corner.quadTo(-64, -54, -48, -54)
            corner.lineTo(-38, -54)
            p.setPen(QPen(QColor(c.accent if active else c.line), 1.8, Qt.SolidLine, Qt.RoundCap))
            for x, y in ((1, 1), (-1, 1), (1, -1), (-1, -1)):
                p.save()
                p.scale(x, y)
                p.drawPath(corner)
                p.restore()

            color = c.accent if active or self.state == "done" else c.text
            p.setPen(QPen(QColor(color), 2.5, Qt.SolidLine, Qt.RoundCap))
            if self.state == "idle":
                p.drawLine(-21, 0, 21, 0)
                p.drawLine(0, -21, 0, 21)
            elif self.state == "ready":
                p.drawRoundedRect(QRectF(-25, -18, 50, 36), 6, 6)
                p.drawLine(-15, 1, -4, 1)
                p.drawLine(3, 1, 15, 1)
                p.drawLine(-15, 8, 15, 8)
            elif self.state == "done":
                p.drawLine(-19, 0, -6, 13)
                p.drawLine(-6, 13, 21, -14)
            elif self.state == "failed":
                p.drawLine(0, -17, 0, 5)
                p.drawPoint(0, 16)
            else:
                p.drawLine(-7, -12, -7, 12)
                p.drawLine(7, -12, 7, 12)

    def _progress(self, p: QPainter) -> None:
        c = self.colors
        p.setPen(QPen(QColor(c.line), 2))
        rect = QRectF(-64, -64, 128, 128)
        p.drawEllipse(rect)
        pulse = monotonic() * 0.19 % 1
        angle = pulse if self.fraction is None else self.fraction
        p.setPen(QPen(QColor(c.accent), 3, Qt.SolidLine, Qt.RoundCap))
        start = angle - 0.12 if self.fraction is None else 0
        p.drawArc(rect, int((0.25 - start) * 5760), int((start - angle) * 5760))
        p.setPen(Qt.NoPen)
        p.setBrush(QColor(c.accent))
        p.drawEllipse(QPointF(64 * sin(2 * pi * angle), -64 * cos(2 * pi * angle)), 4, 4)
        p.setPen(QColor(c.text))
        font = QFont(self.font())
        font.setPixelSize(32)
        p.setFont(font)
        text = "···" if self.fraction is None else f"{self.fraction:.0%}"
        p.drawText(rect, Qt.AlignCenter, text)
