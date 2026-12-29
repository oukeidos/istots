from pathlib import Path
import pytest
from istots import model_store
from istots.derived_assets import resolve_derived_mmproj_output_path

@pytest.fixture(autouse=True)
def cpt_downloads(monkeypatch):
    calls = []
    monkeypatch.setattr(model_store, "_download_pinned_bundle", lambda **kwargs: calls.append(kwargs))
    return calls


def test_setup_default_runtime_assets_downloads_and_materializes_without_hf_by_default(
    monkeypatch,
    cpt_downloads,
    tmp_path: Path,
) -> None:
    gguf_dir = tmp_path / "gguf_model"
    gguf_model_path = gguf_dir / model_store.DEFAULT_GGUF_FILENAME
    gguf_mmproj_path = gguf_dir / model_store.DEFAULT_GGUF_MMPROJ_FILENAME
    gguf_dir.mkdir()
    gguf_mmproj_path.write_bytes(b"mmproj")
    derived_path = resolve_derived_mmproj_output_path(
        base_mmproj=gguf_mmproj_path,
        min_pixels=32768,
    )

    monkeypatch.setattr(
        model_store,
        "download_model",
        lambda model_id, models_dir=None, force=False, cancel_callback=None: pytest.fail(
            "download_model should not run without `with_hf_fallback=True`"
        ),
    )
    monkeypatch.setattr(
        model_store,
        "download_gguf_runtime_assets",
        lambda model_id=model_store.DEFAULT_GGUF_MODEL_ID, models_dir=None, force=False, cancel_callback=None: (
            gguf_dir,
            gguf_model_path,
            gguf_mmproj_path,
        ),
    )

    calls: dict[str, object] = {}

    def fake_materialize_mmproj(
        *,
        base_mmproj,
        min_pixels,
        support_dir=None,
        gguf_py_base_url=None,
        gguf_source_mode="auto",
        force=False,
        output_path=None,
    ):
        calls["base_mmproj"] = base_mmproj
        calls["min_pixels"] = min_pixels
        calls["gguf_source_mode"] = gguf_source_mode
        calls["force"] = force
        calls["output_path"] = output_path
        return derived_path

    monkeypatch.setattr(
        "istots.llama_mmproj.materialize_mmproj",
        fake_materialize_mmproj,
    )

    artifacts = model_store.setup_default_runtime_assets(
        force=True,
        gguf_source_mode="auto",
    )

    assert cpt_downloads == [dict(bundle=model_store.CPT_FLEX_BUNDLE, force=True, cancel_callback=None)]
    assert artifacts.hf_model_dir is None
    assert artifacts.gguf_model_dir == gguf_dir
    assert artifacts.gguf_model_path == gguf_model_path
    assert artifacts.gguf_mmproj_path == gguf_mmproj_path
    assert artifacts.gguf_mmproj_minpix32768_path == derived_path
    assert calls == {
        "base_mmproj": gguf_mmproj_path,
        "min_pixels": 32768,
        "gguf_source_mode": "auto",
        "force": True,
        "output_path": derived_path,
    }


@pytest.mark.parametrize("model_id", [model_store.DEFAULT_MODEL_ID, "org/custom-model"])
def test_setup_default_runtime_assets_optionally_downloads_hf_fallback(
    monkeypatch,
    model_id,
    cpt_downloads,
    tmp_path: Path,
) -> None:
    hf_dir = tmp_path / "hf_model"
    gguf_dir = tmp_path / "gguf_model"
    gguf_model_path = gguf_dir / model_store.DEFAULT_GGUF_FILENAME
    gguf_mmproj_path = gguf_dir / model_store.DEFAULT_GGUF_MMPROJ_FILENAME
    gguf_dir.mkdir()
    gguf_mmproj_path.write_bytes(b"mmproj")
    derived_path = resolve_derived_mmproj_output_path(
        base_mmproj=gguf_mmproj_path,
        min_pixels=32768,
    )
    calls: dict[str, object] = {}

    def fake_download_model(model_id, models_dir=None, force=False, cancel_callback=None):
        calls["download_model"] = {
            "model_id": model_id,
            "models_dir": models_dir,
            "force": force,
            "cancel_callback": cancel_callback,
        }
        return hf_dir

    monkeypatch.setattr(model_store, "download_model", fake_download_model)
    monkeypatch.setattr(
        model_store,
        "download_gguf_runtime_assets",
        lambda model_id=model_store.DEFAULT_GGUF_MODEL_ID, models_dir=None, force=False, cancel_callback=None: (
            gguf_dir,
            gguf_model_path,
            gguf_mmproj_path,
        ),
    )
    monkeypatch.setattr(
        "istots.llama_mmproj.materialize_mmproj",
        lambda **kwargs: derived_path,
    )

    artifacts = model_store.setup_default_runtime_assets(
        force=True,
        with_hf_fallback=True,
        hf_model_id=model_id,
    )

    assert artifacts.hf_model_dir == hf_dir
    assert cpt_downloads == [
        dict(bundle=model_store.RUBY_HF_MODEL_BUNDLE, force=True, cancel_callback=None),
        dict(bundle=model_store.CPT_FLEX_BUNDLE, force=True, cancel_callback=None),
    ]
    assert calls["download_model"] == {
        "model_id": model_id,
        "models_dir": None,
        "force": True,
        "cancel_callback": None,
    }


def test_setup_default_runtime_assets_optionally_downloads_qwen_corrector(monkeypatch, tmp_path: Path) -> None:
    gguf_dir = tmp_path / "gguf_model"
    gguf_model_path = gguf_dir / model_store.DEFAULT_GGUF_FILENAME
    gguf_mmproj_path = gguf_dir / model_store.DEFAULT_GGUF_MMPROJ_FILENAME
    gguf_dir.mkdir()
    gguf_mmproj_path.write_bytes(b"mmproj")
    derived_path = resolve_derived_mmproj_output_path(
        base_mmproj=gguf_mmproj_path,
        min_pixels=32768,
    )
    qwen_dir = tmp_path / "qwen_model"
    qwen_model_path = qwen_dir / model_store.DEFAULT_QWEN_CORRECTOR_MODEL_FILENAME
    qwen_mmproj_path = qwen_dir / model_store.DEFAULT_QWEN_CORRECTOR_MMPROJ_FILENAME

    monkeypatch.setattr(
        model_store,
        "download_model",
        lambda model_id, models_dir=None, force=False, cancel_callback=None: pytest.fail(
            "download_model should not run without `with_hf_fallback=True`"
        ),
    )
    monkeypatch.setattr(
        model_store,
        "download_gguf_runtime_assets",
        lambda model_id=model_store.DEFAULT_GGUF_MODEL_ID, models_dir=None, force=False, cancel_callback=None: (
            gguf_dir,
            gguf_model_path,
            gguf_mmproj_path,
        ),
    )
    qwen_calls: dict[str, object] = {}

    def fake_download_qwen_corrector_assets(
        *,
        model_id=model_store.DEFAULT_QWEN_CORRECTOR_MODEL_ID,
            model_filename=model_store.DEFAULT_QWEN_CORRECTOR_MODEL_FILENAME,
            mmproj_filename=model_store.DEFAULT_QWEN_CORRECTOR_MMPROJ_FILENAME,
            models_dir=None,
            force=False,
            cancel_callback=None,
        ):
        qwen_calls.update(
            {
                "model_id": model_id,
                "model_filename": model_filename,
                "mmproj_filename": mmproj_filename,
                "models_dir": models_dir,
                "force": force,
                "cancel_callback": cancel_callback,
            }
        )
        return qwen_dir, qwen_model_path, qwen_mmproj_path

    monkeypatch.setattr(model_store, "download_qwen_corrector_assets", fake_download_qwen_corrector_assets)
    monkeypatch.setattr(
        "istots.llama_mmproj.materialize_mmproj",
        lambda **kwargs: derived_path,
    )

    artifacts = model_store.setup_default_runtime_assets(
        force=True,
        with_qwen_corrector=True,
    )

    assert artifacts.qwen_corrector_dir == qwen_dir
    assert artifacts.qwen_corrector_model_path == qwen_model_path
    assert artifacts.qwen_corrector_mmproj_path == qwen_mmproj_path
    assert qwen_calls == {
        "model_id": model_store.DEFAULT_QWEN_CORRECTOR_MODEL_ID,
        "model_filename": model_store.DEFAULT_QWEN_CORRECTOR_MODEL_FILENAME,
        "mmproj_filename": model_store.DEFAULT_QWEN_CORRECTOR_MMPROJ_FILENAME,
        "models_dir": None,
        "force": True,
        "cancel_callback": None,
    }


def test_setup_default_runtime_assets_rejects_custom_hf_model_without_opt_in() -> None:
    with pytest.raises(RuntimeError, match="require `with_hf_fallback=True`"):
        model_store.setup_default_runtime_assets(hf_model_id="org/model")


def test_setup_default_runtime_assets_records_diagnostics(monkeypatch, tmp_path: Path) -> None:
    gguf_dir = tmp_path / "gguf_model"
    gguf_model_path = gguf_dir / model_store.DEFAULT_GGUF_FILENAME
    gguf_mmproj_path = gguf_dir / model_store.DEFAULT_GGUF_MMPROJ_FILENAME
    gguf_dir.mkdir()
    gguf_mmproj_path.write_bytes(b"mmproj")
    derived_path = resolve_derived_mmproj_output_path(
        base_mmproj=gguf_mmproj_path,
        min_pixels=32768,
    )
    seen: list[str] = []

    monkeypatch.setattr(
        model_store,
        "append_runtime_diagnostic_event",
        lambda event, **kwargs: seen.append(event),
    )
    monkeypatch.setattr(
        model_store,
        "download_gguf_runtime_assets",
        lambda model_id=model_store.DEFAULT_GGUF_MODEL_ID, models_dir=None, force=False, cancel_callback=None: (
            gguf_dir,
            gguf_model_path,
            gguf_mmproj_path,
        ),
    )
    monkeypatch.setattr(
        "istots.llama_mmproj.materialize_mmproj",
        lambda **kwargs: derived_path,
    )

    artifacts = model_store.setup_default_runtime_assets()

    assert artifacts.gguf_mmproj_minpix32768_path == derived_path
    assert seen == [
        "setup_assets_begin",
        "setup_assets_gguf_start",
        "setup_assets_gguf_complete",
        "setup_assets_mmproj_start",
        "setup_assets_mmproj_complete",
        "setup_assets_complete",
    ]
