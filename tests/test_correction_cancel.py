from __future__ import annotations

from datetime import timedelta
import io
from pathlib import Path
import threading
from types import SimpleNamespace

import pytest
from PIL import Image

from istots import corrector, pipeline
from istots.corrector import CorrectorConfig, CorrectorMode, GeminiConfigurationError
from istots.ocr import OCREngine


@pytest.fixture
def conversion(monkeypatch, tmp_path: Path):
    source = tmp_path / "input.sup"
    source.write_bytes(b"PG")
    output = tmp_path / "output.srt"
    manifest = tmp_path / "corrections.jsonl"
    cache = tmp_path / "cache"
    cancel = threading.Event()
    calls = []
    closed = []

    def frames(*args, **kwargs):
        for index in range(6):
            yield SimpleNamespace(
                raw_index=index, window_id=0, left=0, top=0, right=20, bottom=2,
                start=timedelta(seconds=index), end=timedelta(seconds=index + 1),
                image=Image.new("RGB", (20, 2), (index, 0, 0)),
            )

    def backend(config):
        def recognize(image):
            calls.append(config.role)
            if config.role in ("corrector", "detector"):
                cancel.set()
            return "ABC" if config.role == "ocr" else "ADC"

        return SimpleNamespace(recognize=recognize, close=lambda: closed.append(config.role))

    monkeypatch.setattr(pipeline, "iter_sup_window_frames", frames)
    monkeypatch.setattr(pipeline, "create_ocr_backend", backend)
    monkeypatch.setattr(corrector, "require_gemini_api_key", lambda env: ("fake", "test"))
    monkeypatch.setattr(corrector.urllib.request, "urlopen", lambda *a, **kw: pytest.fail("unexpected HTTP call"))

    def run(*, workers=1, local=False, wider=False, cancel_phase=None, error=pipeline.ConversionCancelledError):
        config = CorrectorConfig(
            mode=CorrectorMode.QWEN_LOCAL if local else CorrectorMode.GEMINI,
            output_path=manifest,
            local_model_path=tmp_path / "qwen.gguf",
            local_mmproj_path=tmp_path / "mmproj.gguf",
            gemini_max_workers=workers,
            cache_dir=cache,
        )
        with pytest.raises(error):
            pipeline.convert_sup_to_srt(
                source, output, engine=OCREngine.LLAMA_SERVER,
                detector_mode="wider" if wider else "default",
                corrector_config=config,
                cancel_event=cancel,
                progress_callback=lambda event: cancel.set() if event.phase == cancel_phase else None,
                verbose=False,
            )
        assert not output.exists()
        assert not manifest.exists()
        assert not list(cache.glob("*.lease"))

    return SimpleNamespace(run=run, cancel=cancel, calls=calls, closed=closed, cache=cache)


@pytest.mark.parametrize("workers", [1, 3])
def test_cancel_during_gemini_stops_new_requests(monkeypatch, conversion, workers):
    started = threading.Barrier(workers, action=conversion.cancel.set, timeout=3)
    requests = []

    def urlopen(request, timeout):
        requests.append(conversion.cancel.is_set())
        started.wait()
        return io.BytesIO(b'{"candidates":[{"content":{"parts":[{"text":"AXC"}]}}]}')

    monkeypatch.setattr(corrector.urllib.request, "urlopen", urlopen)
    conversion.run(workers=workers)
    assert requests == [False] * workers
    assert len(list(conversion.cache.glob("*.json"))) == workers


def test_cancel_during_gemini_request_preparation_prevents_send(monkeypatch, conversion):
    request = corrector.urllib.request.Request

    def prepare(*args, **kwargs):
        prepared = request(*args, **kwargs)
        conversion.cancel.set()
        return prepared

    monkeypatch.setattr(corrector.urllib.request, "Request", prepare)
    conversion.run()


@pytest.mark.parametrize("busy_cache", [True, False], ids=["cache-lease", "retry-backoff"])
@pytest.mark.parametrize("workers", [1, 3])
def test_cancel_interrupts_gemini_wait(monkeypatch, conversion, busy_cache, workers):
    waiting = threading.Barrier(workers, action=conversion.cancel.set, timeout=3)
    requests = []
    waits = []

    def cancel_during_wait(timeout):
        waits.append(timeout)
        waiting.wait()
        return True

    def timeout_request(request, timeout):
        requests.append(conversion.cancel.is_set())
        raise TimeoutError

    if busy_cache:
        monkeypatch.setattr(corrector, "_try_acquire_cache_lease", lambda *a, **kw: (None, None))
    monkeypatch.setattr(corrector.urllib.request, "urlopen", timeout_request)
    monkeypatch.setattr(corrector.random, "uniform", lambda low, high: high)
    monkeypatch.setattr(corrector.time, "sleep", lambda delay: pytest.fail("uninterruptible sleep"))
    monkeypatch.setattr(conversion.cancel, "wait", cancel_during_wait)
    conversion.run(workers=workers)
    assert len(waits) == workers and all(delay > 0 for delay in waits)
    assert requests == ([] if busy_cache else [False] * workers)


def test_gemini_peer_failure_stops_workers_without_cancelling_user_job(monkeypatch, conversion):
    started = threading.Barrier(2, timeout=3)
    stopped = []

    def request(*, abort_event, **kwargs):
        if started.wait() == 0:
            raise GeminiConfigurationError("missing key")
        stopped.append(abort_event.wait(3))
        raise RuntimeError("aborted")

    monkeypatch.setattr(pipeline, "request_gemini_correction", request)
    conversion.run(workers=2, error=GeminiConfigurationError)
    assert stopped == [True]
    assert not conversion.cancel.is_set()


@pytest.mark.parametrize("role", ["corrector", "detector"])
@pytest.mark.parametrize("timeout", [False, True])
def test_cancel_during_local_correction_or_wider_detection_closes_backend(monkeypatch, conversion, role, timeout):
    recognize = pipeline._recognize_single_image

    def recognize_or_timeout(backend, image):
        text = recognize(backend, image)
        if timeout and conversion.cancel.is_set():
            raise TimeoutError
        return text

    monkeypatch.setattr(pipeline, "_recognize_single_image", recognize_or_timeout)
    conversion.run(local=True, wider=role == "detector")
    assert conversion.calls.count(role) == 1
    assert conversion.closed == ["ocr", "ocr-compare", role]


def test_cancel_at_correction_start_skips_backend_setup(conversion):
    conversion.run(local=True, cancel_phase="correcting")
    assert conversion.closed == ["ocr", "ocr-compare"]


def test_cancel_during_image_load_prevents_ocr_request(monkeypatch, conversion):
    def load_image(item):
        conversion.cancel.set()
        return item.image

    monkeypatch.setattr(pipeline, "_prepared_image", load_image)
    conversion.run()
    assert not conversion.calls
    assert conversion.closed == ["ocr"]
