from __future__ import annotations

from datetime import timedelta
from http.client import IncompleteRead
import io
import json
from pathlib import Path
from types import SimpleNamespace
import urllib.error
from unittest.mock import Mock

import pytest
from PIL import Image

from istots import corrector, pipeline
from istots.anchor_merge import apply_union_anchor_merge, build_focus_context
from istots.corrector import CorrectorConfig, CorrectorMode
from istots.ocr import OCREngine, llama_server_backend


def _gemini_response(text, reason="STOP"):
    return {"candidates": [{"finishReason": reason, "content": {"parts": [{"text": text}]}}]}


def _qwen_response(text, reason="stop"):
    return {"choices": [{"finish_reason": reason, "message": {"content": text}}]}


def _response(payload):
    return io.BytesIO(json.dumps(payload).encode())


class _InterruptedStream(io.BytesIO):
    def read(self, *args):
        raise IncompleteRead(b'{"candi', 100)


@pytest.mark.parametrize(
    ("mode", "failed_responses"),
    [
        (CorrectorMode.GEMINI, [_response({"candidates": []})]),
        (CorrectorMode.GEMINI, [_response({"promptFeedback": {"blockReason": "SAFETY"}})]),
        (CorrectorMode.GEMINI, [_response(_gemini_response("ABCYEFG", "SAFETY"))]),
        (CorrectorMode.GEMINI, [_response(_gemini_response("AB", "MAX_TOKENS"))]),
        (CorrectorMode.GEMINI, [_response(_gemini_response(None))]),
        (CorrectorMode.GEMINI, [_response(_gemini_response(" <|end|> "))]),
        (CorrectorMode.GEMINI, [_InterruptedStream(), _InterruptedStream()]),
        (CorrectorMode.GEMINI, [
            urllib.error.HTTPError("test", 503, "unavailable", {}, _InterruptedStream()),
            urllib.error.HTTPError("test", 503, "unavailable", {}, _response(None)),
        ]),
        (CorrectorMode.GEMINI, [io.BytesIO(b'{"candidates":'), io.BytesIO(b"\xff")]),
        (CorrectorMode.QWEN_LOCAL, [_InterruptedStream()]),
        (CorrectorMode.QWEN_LOCAL, [_response(_qwen_response("AB", "length"))]),
        (CorrectorMode.QWEN_LOCAL, [_response(_qwen_response(None))]),
        (CorrectorMode.QWEN_LOCAL, [_response(_qwen_response("\n "))]),
        (CorrectorMode.QWEN_LOCAL, [_response({"choices": []})]),
        (CorrectorMode.QWEN_LOCAL, [io.BytesIO(b'{"choices":')]),
    ],
)
def test_failed_correction_preserves_srt_row_and_next_correction(
    monkeypatch, tmp_path: Path, mode, failed_responses
) -> None:
    frames = [
        SimpleNamespace(
            raw_index=index,
            window_id=0,
            left=0,
            top=0,
            right=width,
            bottom=2,
            start=timedelta(seconds=index),
            end=timedelta(seconds=index + 1),
            image=Image.new("RGB", (width, 2), "white"),
        )
        for index, width in enumerate((20, 24))
    ]
    real_create_backend = pipeline.create_ocr_backend

    def create_backend(config):
        if config.role == "corrector":
            return real_create_backend(config)
        texts = {"ocr": ("ABCDEFG", "GHI"), "ocr-compare": ("ABCXEFG", "GXI")}[config.role]
        return SimpleNamespace(recognize=lambda image: texts[0 if image.width == 20 else 1])

    valid = _gemini_response("GYI") if mode is CorrectorMode.GEMINI else _qwen_response("GYI")
    urlopen = Mock(side_effect=[*failed_responses, _response(valid)])
    monkeypatch.setattr(corrector.urllib.request, "urlopen", urlopen)
    monkeypatch.setattr(corrector, "require_gemini_api_key", lambda env: ("test-key", None))
    monkeypatch.setattr(pipeline, "iter_sup_window_frames", lambda *args, **kwargs: iter(frames))
    monkeypatch.setattr(pipeline, "create_ocr_backend", create_backend)
    monkeypatch.setattr(llama_server_backend, "detect_llama_server_path", lambda path: tmp_path / "llama")
    monkeypatch.setattr(llama_server_backend, "start_llama_server", lambda *args, **kwargs: None)
    input_sup = tmp_path / "test.sup"
    output = tmp_path / "test.srt"
    report = tmp_path / "test.jsonl"
    model = tmp_path / "model.gguf"
    projector = tmp_path / "mmproj.gguf"
    for path in (input_sup, model, projector):
        path.touch()
    result = pipeline.convert_sup_to_srt(
        input_sup=input_sup,
        output_srt=output,
        engine=OCREngine.LLAMA_SERVER,
        corrector_config=CorrectorConfig(
            mode=mode,
            output_path=report,
            local_model_path=model,
            local_mmproj_path=projector,
            cache_dir=tmp_path / "cache",
            gemini_max_workers=1,
            max_attempts=2,
            retry_initial_sleep=0,
        ),
        verbose=False,
    )

    assert urlopen.call_count == len(failed_responses) + 1
    assert result.correction_applied_count == result.correction_fallback_count == 1
    assert output.read_text(encoding="utf-8").splitlines()[2::4] == ["ABCDEFG", "GYI"]
    failed, applied = map(json.loads, report.read_text(encoding="utf-8").splitlines())
    assert failed["corrector_status"] == "fallback_baseline"
    assert failed["corrector_error"] and failed["applied_op_count"] == 0
    assert applied["corrector_status"] == "applied"
    if mode is CorrectorMode.GEMINI:
        (cached,) = (tmp_path / "cache").iterdir()
        assert json.loads(cached.read_text(encoding="utf-8"))["text"] == "GYI"


def test_gemini_retries_read_failure_and_ignores_old_truncated_cache(monkeypatch, tmp_path: Path) -> None:
    payload = _gemini_response("AYC")
    payload["candidates"][0]["content"]["parts"].insert(0, {"thought": True, "text": "analysis"})
    urlopen = Mock(side_effect=[_InterruptedStream(), _response(payload), _response(payload)])
    monkeypatch.setattr(corrector.urllib.request, "urlopen", urlopen)
    monkeypatch.setattr(corrector, "require_gemini_api_key", lambda env: ("test-key", None))
    config = CorrectorConfig(mode=CorrectorMode.GEMINI, cache_dir=tmp_path, retry_initial_sleep=0)

    def request():
        return corrector.request_gemini_correction(config=config, image=Image.new("RGB", (8, 2)), shape="wide")

    expected = ("AYC", "strict_ocr_v1", "analysis")
    assert request() == expected
    assert request() == expected
    assert urlopen.call_count == 2
    (cache,) = tmp_path.iterdir()
    data = json.loads(cache.read_text(encoding="utf-8"))
    data["response"]["candidates"][0]["finishReason"] = "MAX_TOKENS"
    cache.write_text(json.dumps(data), encoding="utf-8")
    assert request() == expected
    assert urlopen.call_count == 3


def test_gemini_auth_failure_is_not_retried_or_downgraded(monkeypatch) -> None:
    urlopen = Mock(side_effect=urllib.error.HTTPError("test", 403, "forbidden", {}, _InterruptedStream()))
    monkeypatch.setattr(corrector.urllib.request, "urlopen", urlopen)
    monkeypatch.setattr(corrector, "require_gemini_api_key", lambda env: ("test-key", None))
    with pytest.raises(urllib.error.HTTPError):
        corrector.request_gemini_correction(
            config=CorrectorConfig(mode=CorrectorMode.GEMINI),
            image=Image.new("RGB", (8, 2)),
            shape="wide",
        )
    assert urlopen.call_count == 1


@pytest.mark.parametrize("option", ["ABCXEFG", "ABCXDEFG"])
@pytest.mark.parametrize("candidate", ["AB", "unrelated", ""])
def test_merge_cannot_delete_agreed_text(option, candidate) -> None:
    rows = build_focus_context("ABCDEFG", option)
    merged = apply_union_anchor_merge("ABCDEFG", candidate, rows)
    assert merged.merged_text == "ABCDEFG"
    assert not merged.applied_ops
