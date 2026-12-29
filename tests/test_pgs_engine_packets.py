"""Decode complete SUP packets including optional PCS fields and ODS continuations."""

from pathlib import Path
from struct import pack

import pytest

from istots.pgs_engine import PgsEngine


def _packet(kind: int, payload: bytes = b"") -> bytes:
    return pack(">2sIIBH", b"PG", 90_000, 0, kind, len(payload)) + payload


def _object(object_id: int, width: int, height: int, parts: list[bytes]) -> bytes:
    size = sum(map(len, parts)) + 4
    geometry = size.to_bytes(3, "big") + pack(">HH", width, height)
    packets = []
    for index, part in enumerate(parts):
        flags = (0x80 if index == 0 else 0) | (0x40 if index == len(parts) - 1 else 0)
        header = pack(">HBB", object_id, 0, flags)
        packets.append(_packet(0x15, header + (geometry if index == 0 else b"") + part))
    return b"".join(packets)


def _pcs(objects: bytes, count: int) -> bytes:
    return _packet(0x16, pack(">HHBHBBBB", 1920, 1080, 0x10, 1, 0x80, 0, 0, count) + objects)


def _display(objects: bytes, count: int, images: bytes) -> bytes:
    windows = pack(">BBHHHH", count, 0, 10, 20, 320, 210)
    if count == 2:
        windows += pack(">BHHHH", 1, 10, 300, 2, 2)
    palette = bytes.fromhex("00 00 01 eb 80 80 ff 02 af 80 80 ff")
    return _pcs(objects, count) + _packet(0x17, windows) + _packet(0x14, palette) + images + _packet(0x80)


def _single_window() -> bytes:
    return _display(pack(">HBBHH", 1, 0, 0, 10, 20), 1, _object(1, 2, 2, [b"\x01\x02\0\0" * 2]))


@pytest.mark.parametrize("predecode_workers", [0, 1])
@pytest.mark.parametrize(
    ("data", "error"),
    [
        (b"P", "header"),
        (_single_window() + b"PG", "header"),
        (_single_window() + _single_window()[:12], "header"),
        (_single_window() + _single_window()[:14], "payload"),
        (_single_window() + _single_window()[:-13], "missing END"),
        (_single_window()[:-13] + _single_window(), "missing END"),
    ],
    ids=["first-header", "tail", "last-header", "payload", "last-end", "middle-end"],
)
def test_truncated_sup_cannot_return_partial_frames(
    tmp_path: Path, predecode_workers: int, data: bytes, error: str
) -> None:
    path = tmp_path / "truncated.sup"
    path.write_bytes(data)
    with pytest.raises(RuntimeError, match=error):
        PgsEngine(path).build_frames(predecode_workers=predecode_workers)


def test_display_set_limit_still_allows_explicit_prefix_inspection(tmp_path: Path) -> None:
    path = tmp_path / "prefix.sup"
    path.write_bytes(_single_window() + b"PG")
    (row,) = PgsEngine(path).parse_display_sets(max_display_sets=1, predecode_workers=1)
    assert row.complete


@pytest.mark.parametrize(
    ("kind", "payload", "error"),
    [
        (0x16, b"\x00" * 10, "PCS"),
        (0x16, b"\x00" * 10 + b"\x01", "PCS"),
        (0x16, b"\x00" * 10 + b"\x01" + pack(">HBBHH", 1, 0, 0x80, 10, 20), "PCS"),
        (0x17, b"\x01\x00", "WDS"),
        (0x14, b"\x00\x00\x01", "PDS"),
        (0x15, bytes.fromhex("0001 00"), "ODS"),
        (0x15, bytes.fromhex("0001 00 c0"), "ODS"),
        (0x15, bytes.fromhex("0001 00 c0 00000c 0002 0002 01010000"), "ODS"),
        (0x15, bytes.fromhex("0001 00 80 00000c 0002 0002 01010000"), "ODS"),
    ],
    ids=["pcs", "object", "crop", "window", "palette", "ods", "geometry", "pixels", "missing-fragment"],
)
def test_truncated_segment_with_valid_packet_length_rejects_partial_results(
    tmp_path: Path, kind: int, payload: bytes, error: str
) -> None:
    path = tmp_path / "truncated-segment.sup"
    pcs = b"" if kind == 0x16 else _pcs(pack(">HBBHH", 1, 0, 0, 10, 20), 1)
    path.write_bytes(_single_window() + pcs + _packet(kind, payload) + _packet(0x80))
    with pytest.raises(RuntimeError, match=error):
        PgsEngine(path).parse_display_sets(include_decoded_pixels=False)


@pytest.mark.parametrize("predecode_workers", [0, 1])
@pytest.mark.parametrize("tail_size", [None, 1, 2])
def test_ods_continuations_preserve_all_pixels(
    tmp_path: Path, predecode_workers: int, tail_size: int | None
) -> None:
    # The first 11-byte header and 65,524 RLE bytes fill a maximum-size packet.
    rle = (b"\x01\x02" * 160 + b"\0\0") * 210
    parts = [rle[:65_524], rle[65_524:]]
    if tail_size:
        parts[-1:] = [parts[-1][:-tail_size], parts[-1][-tail_size:]]
    path = tmp_path / "split.sup"
    obj = pack(">HBBHH", 1, 0, 0, 10, 20)
    path.write_bytes(_display(obj, 1, _object(1, 320, 210, parts)))

    (row,) = PgsEngine(path).parse_display_sets(predecode_workers=predecode_workers)
    assert row.complete
    (window,) = row.decoded_windows
    assert window.size == (320, 210)
    assert all(bytes(line) == bytes([20, 80]) * 160 for line in window.pixels)


def test_ods_mismatched_version_cannot_complete_an_object(tmp_path: Path) -> None:
    first = bytes.fromhex("0001 00 80 00000c 0002 0002 01010000")
    wrong_version = bytes.fromhex("0001 01 40 02020000")
    path = tmp_path / "missing-fragment.sup"
    obj = pack(">HBBHH", 1, 0, 0, 10, 20)
    path.write_bytes(_display(obj, 1, _packet(0x15, first) + _packet(0x15, wrong_version)))

    with pytest.raises(RuntimeError, match="ODS"):
        PgsEngine(path).parse_display_sets(predecode_workers=1)


@pytest.mark.parametrize("flags", [0, 0x40, 0x80, 0xC0])
def test_forced_object_keeps_following_window(tmp_path: Path, flags: int) -> None:
    first = pack(">HBBHH", 1, 0, flags, 10, 20)
    if flags & 0x80:
        first += pack(">HHHH", 1, 0, 1, 2)
    second = pack(">HBBHH", 2, 1, 0, 10, 300)
    images = _object(1, 2, 2, [b"\x01\x02\0\0" * 2]) + _object(2, 2, 2, [b"\x01\x01\0\0" * 2])
    path = tmp_path / "two-windows.sup"
    path.write_bytes(_display(first + second, 2, images))

    (row,) = PgsEngine(path).parse_display_sets(include_decoded_pixels=False)
    assert row.complete
    assert row.pcs is not None
    assert [window.object_ids for window in row.decoded_windows] == [(1,), (2,)]
    assert list(row.decoded_windows[0].pixels[0]) == ([80] if flags & 0x80 else [20, 80])
    assert row.decoded_windows[1].size == (2, 2)
    assert row.pcs.objects[0].cropped is bool(flags & 0x80)
    assert row.pcs.objects[0].forced is bool(flags & 0x40)
