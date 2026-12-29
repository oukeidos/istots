"""Verify publication and recovery through the actual CLI, pipeline and writers."""

from concurrent.futures import ThreadPoolExecutor
from datetime import timedelta
import errno
import os
import threading
from types import SimpleNamespace

from PIL import Image
import pytest

from istots import atomic_writer, cli, corrector, detector, pipeline
from istots.srt_writer import SubtitleEntry, write_srt


@pytest.fixture
def one_row(monkeypatch, tmp_path):
    row = SimpleNamespace(
        image=Image.new("RGB", (32, 16)), raw_index=0, window_id=0,
        left=0, top=0, right=32, bottom=16, start=timedelta(), end=timedelta(seconds=1),
    )
    monkeypatch.setattr(pipeline, "iter_sup_window_frames", lambda *a, **kw: iter([row]))
    backend = SimpleNamespace(recognize=lambda image: "recognized", close=lambda: None)
    monkeypatch.setattr(pipeline, "create_ocr_backend", lambda config: backend)
    (tmp_path / "input.sup").touch()
    return backend


def convert(tmp_path, *options):
    return cli.run([
        "convert", str(tmp_path / "input.sup"), str(tmp_path / "out.srt"),
        "--no-temp-ocr-image-files", *options,
    ])


@pytest.mark.parametrize("data", [b"", b"PG", b"PG" + bytes(10), b"PG" + bytes(8) + b"\x16\x00\x01\x00"])
def test_bad_input_cannot_overwrite_even_with_force(monkeypatch, tmp_path, data):
    (tmp_path / "input.sup").write_bytes(data)
    out = tmp_path / "out.srt"
    out.write_text("original")
    monkeypatch.setattr(pipeline, "create_ocr_backend", lambda config: pytest.fail("loaded OCR"))
    assert convert(tmp_path, "--force") == 1
    assert out.read_text() == "original"


@pytest.mark.parametrize("mode", ["default", "fast", "detector", "corrector"])
def test_blank_recognition_preserves_every_artifact(tmp_path, monkeypatch, one_row, mode):
    one_row.recognize = lambda image: "  \n "
    paths = [tmp_path / name for name in ("out.srt", "detector.jsonl", "corrector.jsonl")]
    for path in paths:
        path.write_text("original")
    args = ["--force"]
    if mode == "fast":
        args.extend(["--ocr-mode", "fast", "--srt-policy", "overlap"])
    if mode in {"detector", "corrector"}:
        args.extend(["--detector-output", str(paths[1])])
    if mode == "corrector":
        args.extend(["--corrector", "gemini", "--corrector-output", str(paths[2])])
        monkeypatch.setattr("istots.app.convert.require_gemini_api_key", lambda *a: ("mock", "mock"))
        monkeypatch.setattr(pipeline, "request_gemini_correction", lambda **kw: pytest.fail("sent request"))
    assert convert(tmp_path, *args) == 1
    assert all(path.read_text() == "original" for path in paths)


@pytest.mark.parametrize("prompt", [True, False])
def test_explicit_approval_allows_replacing_existing_srt(tmp_path, one_row, monkeypatch, prompt):
    out = tmp_path / "out.srt"
    out.write_text("original")
    monkeypatch.setattr(cli, "_can_prompt_for_overwrite", lambda: prompt)
    monkeypatch.setattr(cli, "_confirm_overwrite", lambda path: path == out)
    assert convert(tmp_path, *([] if prompt else ["--force"])) == 0
    assert "recognized" in out.read_text()


def test_approval_does_not_extend_to_another_path_created_during_ocr(tmp_path, one_row, monkeypatch):
    out = tmp_path / "out.srt"
    out.write_text("original")
    manifest = tmp_path / "detector.jsonl"
    monkeypatch.setattr(cli, "_can_prompt_for_overwrite", lambda: True)
    monkeypatch.setattr(cli, "_confirm_overwrite", lambda path: path == out)

    def recognize(image):
        manifest.write_text("another conversion")
        return "read"

    one_row.recognize = recognize
    assert convert(tmp_path, "--detector-output", str(manifest)) == 1
    assert manifest.read_text() == "another conversion"
    assert out.read_text() == "original"


@pytest.mark.parametrize("kind", ["srt", "detector", "corrector"])
def test_file_appearing_during_flush_is_not_replaced(tmp_path, monkeypatch, kind):
    path = tmp_path / "output"
    monkeypatch.setattr(os, "fsync", lambda fd: path.write_text("other process"))
    with pytest.raises(FileExistsError):
        if kind == "srt":
            write_srt([SubtitleEntry(1, timedelta(), timedelta(seconds=1), "hello")], path)
        elif kind == "detector":
            detector.write_hybrid_detector_records(path, [])
        else:
            corrector.write_correction_records(path, [])
    assert path.read_text() == "other process"
    assert list(tmp_path.iterdir()) == [path]


def test_concurrent_publication_has_only_one_winner(tmp_path):
    path = tmp_path / "destination.srt"
    barrier = threading.Barrier(2)

    def publish(text):
        def prepare(handle):
            handle.write(text)
            barrier.wait(timeout=5)

        try:
            atomic_writer.atomic_write_text_file(path, prepare, overwrite=False)
        except FileExistsError:
            return None
        return text

    with ThreadPoolExecutor(max_workers=2) as pool:
        results = list(pool.map(publish, ["first", "second"]))
    assert results.count(None) == 1
    assert path.read_text() in results
    assert list(tmp_path.iterdir()) == [path]


@pytest.mark.parametrize("code", [errno.ENOSPC, errno.EIO])
def test_sync_failure_aborts_publication_even_with_force(tmp_path, monkeypatch, one_row, code):
    path = tmp_path / "out.srt"
    path.write_text("original")

    def fail(fd):
        raise OSError(code, os.strerror(code))

    monkeypatch.setattr(os, "fsync", fail)
    assert convert(tmp_path, "--force") == 1
    assert path.read_text() == "original"
    assert not list(tmp_path.glob("*.tmp"))


@pytest.mark.parametrize("mode", ["default", "fast"])
@pytest.mark.parametrize("failure", ["missing", "load"])
def test_unavailable_optional_ruby_model_keeps_primary_text(
    tmp_path, one_row, monkeypatch, caplog, mode, failure,
):
    tagged = "<ruby>字<rt>じ</rt></ruby>"
    one_row.recognize = lambda image: tagged
    monkeypatch.setenv("ISTOTS_HF_RUBY_MODEL_ID", "custom/local-1.6")

    def lookup(model_id):
        assert model_id == "custom/local-1.6"
        if failure == "missing":
            raise RuntimeError("not available locally")
        return tmp_path / "model"

    def create(config):
        if config.role == "ocr-compare":
            raise OSError("model unavailable")
        return one_row

    monkeypatch.setattr(pipeline, "ensure_local_model", lookup)
    monkeypatch.setattr(pipeline, "create_ocr_backend", create)
    result = pipeline.convert_sup_to_srt(
        tmp_path / "input.sup", tmp_path / "out.srt", engine="hf",
        hf_device="cpu", ocr_mode=mode, use_temp_ocr_image_files=False,
    )
    assert result.ruby_unresolved_count == 1
    assert tagged in result.output_srt.read_text(encoding="utf-8")
    assert "Keeping the primary OCR" in caplog.text


@pytest.mark.parametrize("failed_file", [1, 2, 3])
def test_manifest_batch_sync_error_does_not_publish_partial_results(
    tmp_path, one_row, monkeypatch, failed_file,
):
    paths = [tmp_path / name for name in ("out.srt", "detect.jsonl", "correct.jsonl")]
    for path in paths:
        path.write_text("original")
    syncs = 0

    def fail_on_nth_sync(fd):
        nonlocal syncs
        syncs += 1
        if syncs == failed_file:
            raise OSError(errno.ENOSPC, "No space left")

    monkeypatch.setattr(os, "fsync", fail_on_nth_sync)
    monkeypatch.setattr("istots.app.convert.require_gemini_api_key", lambda *a: ("mock", "mock"))
    monkeypatch.setattr(pipeline, "request_gemini_correction", lambda **kw: pytest.fail("unexpected request"))
    assert convert(
        tmp_path, "--force", "--detector-output", str(paths[1]),
        "--corrector", "gemini", "--corrector-output", str(paths[2]),
    ) == 1
    assert syncs == failed_file
    assert all(path.read_text() == "original" for path in paths)
    assert not list(tmp_path.glob("*.tmp"))
