from __future__ import annotations

from contextlib import ExitStack
from dataclasses import asdict, dataclass
from pathlib import Path

from istots.atomic_writer import atomic_write_jsonl


def detector_comparison_key(text: str) -> str:
    """Ignore whitespace and ASCII width while preserving kana and punctuation."""
    return "".join(
        chr(ord(char) - 0xFEE0) if "！" <= char <= "～" else char
        for char in text if not char.isspace()
    )


@dataclass(frozen=True)
class HybridDetectorRecord:
    index: int
    raw_index: int
    window_id: int
    start_ms: int
    end_ms: int
    detector_branch: str
    shape: str
    ratio: float
    option_role: str
    baseline_text: str
    option_text: str
    diff_label: str
    meaningful: bool
    char_error_rate: float
    source_tags: tuple[str, ...] = ()
    alternate_source_kind: str | None = None
    dominant_family: str | None = None
    family_current_char: str | None = None
    family_alternate_char: str | None = None
    family_support_rows: int | None = None
    family_pure_rows: int | None = None
    family_mixed_rows: int | None = None
    family_agreement_rows: int | None = None


def write_hybrid_detector_records(
    path: Path, records: list[HybridDetectorRecord], *, overwrite: bool = False, batch: ExitStack | None = None,
) -> None:
    atomic_write_jsonl(
        path, (asdict(record) for record in records), ensure_ascii=False, overwrite=overwrite, batch=batch,
    )
