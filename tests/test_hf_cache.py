"""Storage contract tests: no network, tiny real Hub cache fixtures."""

from __future__ import annotations

import hashlib
import os
import subprocess
import sys
from pathlib import Path

import huggingface_hub
import pytest
from huggingface_hub import constants

from istots import llama_runtime, model_store
from istots.derived_assets import resolve_derived_mmproj_output_path


@pytest.fixture
def cached_bundle(monkeypatch, tmp_path):
    monkeypatch.setattr(constants, "HF_HUB_CACHE", str(tmp_path / "hub"))
    bundle = model_store.PinnedSnapshotBundle(
        model_store.DEFAULT_GGUF_MODEL_ID,
        "a" * 40,
        {
            name: hashlib.sha256(data).hexdigest()
            for name, data in (
                (model_store.DEFAULT_GGUF_FILENAME, b"model"),
                (model_store.DEFAULT_GGUF_MMPROJ_FILENAME, b"projector"),
            )
        },
    )
    monkeypatch.setattr(model_store, "DEFAULT_GGUF_RUNTIME_BUNDLE", bundle)
    repo = tmp_path / "hub" / ("models--" + bundle.repo_id.replace("/", "--"))
    snapshot = repo / "snapshots" / bundle.revision
    snapshot.mkdir(parents=True)
    blobs = repo / "blobs"
    blobs.mkdir()
    for name, data in (
        (model_store.DEFAULT_GGUF_FILENAME, b"model"),
        (model_store.DEFAULT_GGUF_MMPROJ_FILENAME, b"projector"),
    ):
        blob = blobs / hashlib.sha256(data).hexdigest()
        blob.write_bytes(data)
        (snapshot / name).symlink_to(blob)
    return bundle, snapshot


def test_offline_lookup_uses_pinned_revision_not_main(cached_bundle, monkeypatch):
    bundle, snapshot = cached_bundle

    def fail_network(*args, **kwargs):
        pytest.fail("Runtime lookup must not access the network")

    monkeypatch.setattr(huggingface_hub.HfApi, "repo_info", fail_network)
    assert model_store.resolve_local_model_path(bundle.repo_id) == snapshot


def test_incomplete_snapshot_is_not_ready(cached_bundle):
    bundle, snapshot = cached_bundle
    (snapshot / model_store.DEFAULT_GGUF_MMPROJ_FILENAME).unlink()
    with pytest.raises(RuntimeError, match="incomplete.*istots setup"):
        model_store.resolve_local_model_path(bundle.repo_id)


def _cache_custom_gguf(tmp_path):
    repo = tmp_path / "hub" / "models--org--paddle-gguf"
    custom = repo / "snapshots" / ("c" * 40)
    custom.mkdir(parents=True)
    (repo / "refs").mkdir()
    (repo / "refs" / "main").write_text(custom.name, encoding="utf-8")
    (custom / model_store.DEFAULT_GGUF_FILENAME).write_bytes(b"custom")
    return custom


def test_custom_gguf_selection_with_default_and_comparison_cached(cached_bundle, monkeypatch, tmp_path):
    _, default = cached_bundle
    model_id = "org/paddle-gguf"
    custom = _cache_custom_gguf(tmp_path)
    (custom / model_store.DEFAULT_GGUF_MMPROJ_FILENAME).write_bytes(b"custom projector")
    compare = model_store.DETECTOR_GGUF_BUNDLE
    compare_repo = tmp_path / "hub" / ("models--" + compare.repo_id.replace("/", "--"))
    compare_dir = compare_repo / "snapshots" / compare.revision
    compare_dir.mkdir(parents=True)
    for name in compare.file_hashes:
        (compare_dir / name).write_bytes(b"compare")

    with monkeypatch.context() as setup:
        setup.setattr(huggingface_hub, "snapshot_download", lambda **kwargs: str(custom))
        _, model, projector = model_store.download_gguf_runtime_assets(model_id=model_id)

    monkeypatch.setattr(huggingface_hub.HfApi, "repo_info", lambda *a, **kw: pytest.fail("Unexpected network"))
    monkeypatch.setenv(model_store.GGUF_MODEL_ID_ENV, model_id)
    monkeypatch.setenv("ISTOTS_DERIVED_MMPROJ_DIR", str(tmp_path / "derived"))
    for role in ("ocr", "ocr-fast", "detector"):
        spec = llama_runtime.build_llama_server_launch_spec(role=role, binary_path=tmp_path / "llama")
        assert spec.model_path == model
        expected = resolve_derived_mmproj_output_path(base_mmproj=projector) if role == "ocr-fast" else projector
        assert spec.mmproj_path == expected
    assets = llama_runtime.resolve_llama_server_role_assets("ocr-compare")
    assert assets.model_path == compare_dir / model_store.DETECTOR_GGUF_FILENAME
    assert assets.mmproj_path == compare_dir / model_store.DETECTOR_GGUF_MMPROJ_FILENAME
    monkeypatch.delenv(model_store.GGUF_MODEL_ID_ENV)
    assets = llama_runtime.resolve_llama_server_role_assets("ocr")
    assert assets.model_path == (default / model_store.DEFAULT_GGUF_FILENAME).resolve()


@pytest.mark.parametrize("incomplete", [False, True])
def test_custom_gguf_missing_assets_keep_setup_guidance(cached_bundle, monkeypatch, tmp_path, incomplete):
    if incomplete:
        _cache_custom_gguf(tmp_path)
    monkeypatch.setenv(model_store.GGUF_MODEL_ID_ENV, "org/paddle-gguf")
    with pytest.raises(RuntimeError, match="istots setup --gguf-model-id org/paddle-gguf"):
        llama_runtime.resolve_llama_server_role_assets("ocr-fast")


def test_missing_cache_has_setup_guidance(monkeypatch, tmp_path):
    monkeypatch.setattr(constants, "HF_HUB_CACHE", str(tmp_path / "empty"))
    for repo, command in (
        (model_store.DEFAULT_MODEL_ID, "--with-hf-fallback"),
        (model_store.DEFAULT_QWEN_CORRECTOR_MODEL_ID, "--with-qwen-corrector"),
    ):
        with pytest.raises(RuntimeError, match=command):
            model_store.resolve_local_model_path(repo)


@pytest.mark.parametrize("kind", ["hf", "gguf"])
def test_previous_version_cache_does_not_satisfy_current_default(monkeypatch, tmp_path, kind):
    monkeypatch.setattr(constants, "HF_HUB_CACHE", str(tmp_path / "hub"))
    bundle = (model_store.DEFAULT_HF_MODEL_BUNDLE if kind == "hf"
              else model_store.DEFAULT_GGUF_RUNTIME_BUNDLE)
    old_repo = "PaddlePaddle/PaddleOCR-VL-1.5" + ("-GGUF" if kind == "gguf" else "")
    old_snapshot = (tmp_path / "hub" / ("models--" + old_repo.replace("/", "--"))
                    / "snapshots" / bundle.revision)
    old_snapshot.mkdir(parents=True)
    # Even complete files at the requested revision in a different model repo
    # must not make that repository a fallback for the current default.
    for name in bundle.file_hashes:
        (old_snapshot / name).write_bytes(b"previous model")
    monkeypatch.setattr(huggingface_hub.HfApi, "repo_info",
                        lambda *a, **kw: pytest.fail("Offline lookup accessed the network"))
    with pytest.raises(RuntimeError, match="istots setup"):
        model_store.resolve_local_model_path(bundle.repo_id)
    assert all((old_snapshot / name).read_bytes() == b"previous model"
               for name in bundle.file_hashes)


@pytest.mark.parametrize("force", [False, True])
def test_download_uses_hub_cache_without_deleting_other_files(
    cached_bundle, monkeypatch, force
):
    bundle, snapshot = cached_bundle
    unrelated = snapshot.parent / "unrelated"
    unrelated.mkdir()
    sentinel = unrelated / "keep"
    sentinel.write_bytes(b"keep")
    calls = []

    def download(**kwargs):
        calls.append(kwargs)
        return str(snapshot)

    monkeypatch.setattr(huggingface_hub, "snapshot_download", download)
    monkeypatch.setenv("HF_HUB_DISABLE_XET", "0")
    target, model, mmproj = model_store.download_gguf_runtime_assets(force=force)
    assert target == snapshot
    assert model.name == model_store.DEFAULT_GGUF_FILENAME
    assert mmproj.name == model_store.DEFAULT_GGUF_MMPROJ_FILENAME
    assert calls == [
        dict(
            repo_id=bundle.repo_id,
            revision=bundle.revision,
            allow_patterns=list(bundle.file_hashes),
            force_download=force,
        )
    ]
    assert sentinel.read_bytes() == b"keep"
    assert os.environ["HF_HUB_DISABLE_XET"] == "0"
    assert sorted(p.name for p in snapshot.iterdir()) == sorted(bundle.file_hashes)


def test_hash_mismatch_does_not_delete_shared_snapshot(cached_bundle, monkeypatch):
    bundle, snapshot = cached_bundle
    monkeypatch.setattr(
        huggingface_hub, "snapshot_download", lambda **kw: str(snapshot)
    )
    (snapshot / model_store.DEFAULT_GGUF_FILENAME).write_bytes(b"corrupt")
    with pytest.raises(RuntimeError, match="failed hash check"):
        model_store.download_gguf_runtime_assets()
    assert snapshot.is_dir()


def test_local_directory_is_used_without_hub(monkeypatch, tmp_path):
    (tmp_path / "config.json").write_text("{}")
    monkeypatch.setattr(
        huggingface_hub,
        "snapshot_download",
        lambda **kw: pytest.fail("Unexpected Hub lookup"),
    )
    assert model_store.ensure_local_model(str(tmp_path)) == tmp_path
    with pytest.raises(RuntimeError, match="must be a Hugging Face repo ID"):
        model_store.download_model(str(tmp_path), force=True)


def test_derived_key_tracks_content_settings_and_version(tmp_path, monkeypatch):
    from istots import derived_assets

    source = tmp_path / "source.gguf"
    source.write_bytes(b"original")
    root = tmp_path / "derived"

    def resolve(**kw):
        return resolve_derived_mmproj_output_path(
            base_mmproj=source, derived_root=root, **kw
        )

    first = resolve()
    assert first.is_relative_to(root)
    assert resolve(min_pixels=12345) != first
    source.write_bytes(b"changed")
    second = resolve()
    assert second != first
    monkeypatch.setattr(derived_assets, "MMPROJ_DERIVATION_VERSION", "2")
    assert resolve() != second
    assert source.read_bytes() == b"changed"


@pytest.mark.parametrize(
    "settings, suffix",
    [
        ({}, ".cache/huggingface/hub"),
        ({"XDG_CACHE_HOME": "xdg"}, "xdg/huggingface/hub"),
        ({"XDG_CACHE_HOME": "xdg", "HF_HOME": "hf"}, "hf/hub"),
        ({"HF_HOME": "hf", "HF_HUB_CACHE": "hub"}, "hub"),
    ],
)
def test_hf_environment_precedence_in_fresh_process(tmp_path, settings, suffix):
    env = os.environ.copy()
    for key in ("HF_HOME", "HF_HUB_CACHE", "HUGGINGFACE_HUB_CACHE", "XDG_CACHE_HOME"):
        env.pop(key, None)
    env["HOME"] = str(tmp_path)
    env["ISTOTS_MODELS_DIR"] = str(tmp_path / "obsolete")
    env.update({key: str(tmp_path / value) for key, value in settings.items()})
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            "from huggingface_hub.constants import HF_HUB_CACHE; print(HF_HUB_CACHE)",
        ],
        env=env,
        check=True,
        capture_output=True,
        text=True,
    )
    assert Path(result.stdout.strip()) == tmp_path / suffix


@pytest.mark.parametrize("kind", ["hf", "qwen"])
def test_optional_bundles_keep_pinned_revision_and_hashes(monkeypatch, tmp_path, kind):
    if kind == "hf":
        repo = model_store.DEFAULT_MODEL_ID
        files = {"config.json": b"{}", "model.safetensors": b"weights"}
        attribute = "DEFAULT_HF_MODEL_BUNDLE"
    else:
        repo = model_store.DEFAULT_QWEN_CORRECTOR_MODEL_ID
        files = {
            **{name: b"shard" for name in model_store.DEFAULT_QWEN_CORRECTOR_BUNDLE.file_hashes},
            model_store.DEFAULT_QWEN_CORRECTOR_MMPROJ_FILENAME: b"projector",
        }
        attribute = "DEFAULT_QWEN_CORRECTOR_BUNDLE"
    bundle = model_store.PinnedSnapshotBundle(
        repo,
        "b" * 40,
        {name: hashlib.sha256(data).hexdigest() for name, data in files.items()},
    )
    monkeypatch.setattr(model_store, attribute, bundle)
    for name, data in files.items():
        (tmp_path / name).parent.mkdir(exist_ok=True, parents=True)
        (tmp_path / name).write_bytes(data)
    calls = []

    def download(**kwargs):
        calls.append(kwargs)
        return str(tmp_path)

    monkeypatch.setattr(huggingface_hub, "snapshot_download", download)
    if kind == "hf":
        assert model_store.download_model(repo) == tmp_path
    else:
        assert model_store.download_qwen_corrector_assets()[0] == tmp_path
    assert calls[0]["revision"] == bundle.revision
    assert calls[0]["allow_patterns"] == list(files)


def test_custom_qwen_download_selects_only_requested_weights(monkeypatch, tmp_path):
    calls = []
    for name in ("chosen.gguf", "projector.gguf"):
        (tmp_path / name).write_bytes(b"data")

    def download(**kwargs):
        calls.append(kwargs)
        return str(tmp_path)

    monkeypatch.setattr(huggingface_hub, "snapshot_download", download)
    model_store.download_qwen_corrector_assets(
        model_id="org/custom",
        model_filename="chosen.gguf",
        mmproj_filename="projector.gguf",
    )
    assert calls[0]["allow_patterns"] == [
        "chosen.gguf",
        "projector.gguf",
        "LICENSE*",
        "README*",
        "*.json",
    ]
    assert "local_dir" not in calls[0]


def test_cancel_before_download(monkeypatch):
    monkeypatch.setattr(
        huggingface_hub,
        "snapshot_download",
        lambda **kw: pytest.fail("Download after cancel"),
    )

    def cancel():
        raise RuntimeError("cancelled")

    with pytest.raises(RuntimeError, match="cancelled"):
        model_store.download_gguf_runtime_assets(cancel_callback=cancel)


def test_real_projector_materialization_preserves_cached_source(monkeypatch, tmp_path):
    import gguf
    from istots import llama_mmproj

    source = tmp_path / "original.gguf"
    writer = gguf.GGUFWriter(str(source), "clip")
    writer.add_uint32(llama_mmproj.MMPROJ_MIN_PIXELS_KEY, 112896)
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()
    before = source.read_bytes()
    monkeypatch.setattr(llama_mmproj, "load_known_good_gguf", lambda **kw: gguf)
    monkeypatch.setenv("ISTOTS_DERIVED_MMPROJ_DIR", str(tmp_path / "derived"))
    result = llama_mmproj.materialize_mmproj(base_mmproj=source)
    assert result.is_relative_to(tmp_path / "derived")
    assert llama_mmproj.read_mmproj_min_pixels(result, gguf_module=gguf) == 32768
    assert source.read_bytes() == before
    assert llama_mmproj.materialize_mmproj(base_mmproj=source) == result


@pytest.mark.parametrize("command", ["setup", "convert", "smoke", "doctor"])
def test_cli_rejects_obsolete_models_dir(command, tmp_path, capsys):
    from istots import cli

    with pytest.raises(SystemExit) as error:
        cli.run(
            [
                command,
                *(["input.sup", "output.srt"] if command == "convert" else ["runtime", "paddle"] if command == "doctor" else []),
                "--models-dir",
                str(tmp_path),
            ]
        )
    assert error.value.code == 2
    assert "unrecognized arguments: --models-dir" in capsys.readouterr().err
