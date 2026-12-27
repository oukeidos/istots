"""Optional desktop interface for single-file SUP conversion."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys


def main() -> int:
    parser = argparse.ArgumentParser(prog="istots-gui", description=__doc__)
    parser.add_argument("input_sup", type=Path, nargs="?", help="SUP file to open")
    args = parser.parse_args()
    try:
        from PySide6.QtWidgets import QApplication
    except ModuleNotFoundError as exc:
        if exc.name != "PySide6":
            raise
        parser.error("Install the GUI extra first with 'uv sync --extra gui'.")

    from .window import Converter

    app = QApplication([sys.argv[0]])
    app.setApplicationName("IStoTS")
    app.setStyle("Fusion")
    window = Converter()
    window.show()
    if args.input_sup:
        window.select_file(args.input_sup)
    return app.exec()
