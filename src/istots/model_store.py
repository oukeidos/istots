from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

from istots.derived_assets import resolve_derived_mmproj_output_path
from istots.runtime_diagnostics import append_runtime_diagnostic_event

DEFAULT_MODEL_ID = "PaddlePaddle/PaddleOCR-VL-1.8"
RUBY_HF_MODEL_ID = "PaddlePaddle/PaddleOCR-VL-1.6"
DEFAULT_GGUF_MODEL_ID = "PaddlePaddle/PaddleOCR-VL-1.8-GGUF"
GGUF_MODEL_ID_ENV = "ISTOTS_GGUF_MODEL_ID"
DEFAULT_GGUF_FILENAME = "PaddleOCR-VL-1.8-GGUF.gguf"
DEFAULT_GGUF_MMPROJ_FILENAME = "PaddleOCR-VL-1.8-GGUF-mmproj.gguf"
DETECTOR_GGUF_MODEL_ID = "PaddlePaddle/PaddleOCR-VL-1.6-GGUF"
DETECTOR_GGUF_FILENAME = "PaddleOCR-VL-1.6-GGUF.gguf"
DETECTOR_GGUF_MMPROJ_FILENAME = "PaddleOCR-VL-1.6-GGUF-mmproj.gguf"
DEFAULT_QWEN_CORRECTOR_MODEL_ID = "unsloth/Qwen4-35B-A3B-GGUF"
DEFAULT_QWEN_CORRECTOR_MODEL_FILENAME = "UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf"
DEFAULT_QWEN_CORRECTOR_MMPROJ_FILENAME = "mmproj-BF16.gguf"


@dataclass(frozen=True)
class SetupArtifacts:
    hf_model_dir: Path | None
    gguf_model_dir: Path
    gguf_model_path: Path
    gguf_mmproj_path: Path
    gguf_mmproj_minpix32768_path: Path
    qwen_corrector_dir: Path | None = None
    qwen_corrector_model_path: Path | None = None
    qwen_corrector_mmproj_path: Path | None = None


@dataclass(frozen=True)
class PinnedSnapshotBundle:
    repo_id: str
    revision: str
    file_hashes: dict[str, str]


DEFAULT_HF_MODEL_BUNDLE = PinnedSnapshotBundle(
    repo_id=DEFAULT_MODEL_ID,
    revision="104b2c073daf3dd0fa96d2f1eca46c5002f0e6f5",
    file_hashes={
        ".gitattributes": "34448b82c17d60fec9b65b1f093c115ddbaadc04beb1b0140b6bfed2e012a930",
        "README.md": "fa140e6b92812e1d967c47efd97e2187c54332bd6eb861ebd7ed91aa198e2b88",
        "added_tokens.json": "d6c4f5455c5a5f4fe27fc12fcb48e1823829ace3cf43c64fd9f08199e0c91a73",
        "args.json": "9501eb9da38efe63b44bccc44b3ed963a8ab1037221488a02ca9bdbe230f2242",
        "chat_template.jinja": "2f27812dab7f333e471884e0c803d807f11953d5453140dfb1aaba234f872bc8",
        "config.json": "7dc0128ff592e66934f0894d894fef61a960a9446995801ff98c895b77c0c7f3",
        "configuration_paddleocr_vl.py": "753dd93654c3a9c8c85a3eaee1e3092dd12591b0f2dce0305e1abfb7a41ff160",
        "generation_config.json": "f688e88f7f102d267e2d4b774b521f019f92ad279ad4b9cfbf7d1fd9f6abd28c",
        "image_processing_paddleocr_vl.py": "a4fa521b9cb16e207f94b7f2d16427771776dfc634420d319fc4916ee58049ec",
        "inference.yml": "3e94fc4aa69fefdab01d6b7c42dc6e36826650de362354583c7d24f3d56477f8",
        "model.safetensors": "f81de9c1db9fa5efcc0e7b330ae139303293706c071bbaeea2b0e8cd21c66b61",
        "modeling_paddleocr_vl.py": "4b2f0c894be95b48fa6dcf18745b8307efe1290725a258f65c6c8b503b69c060",
        "preprocessor_config.json": "111872ab1e8bb7fd040ac5087bfced7ab8f011f02139b088cba294964c3b1d0e",
        "processing_paddleocr_vl.py": "e29cb1e5f275f2bd3ce051bd5c9983a33894e693b2823a0e13d4c07c8c4f9e13",
        "processor_config.json": "1568858960a9760c54431dae693a6152e601ff55cdf6d2eab97a4a99958faea0",
        "special_tokens_map.json": "215bf3a1b155fafe3497f8790bedf280af92d29c2f0286c2f87a5c78baff8f7c",
        "tokenizer.json": "c8a215a59183d0d0781adc33bacd3ce6162716f7fd568fb30234a74d69803a7d",
        "tokenizer.model": "34ef7db83df785924fb83d7b887b6e822a031c56e15cff40aaf9b982988180df",
        "tokenizer_config.json": "60a639c9e6933f4b4f14fa53a57bc15eb3d14ea6909637577582c27975d37c23",
    },
)
RUBY_HF_MODEL_BUNDLE = PinnedSnapshotBundle(
    repo_id=RUBY_HF_MODEL_ID,
    revision="c5630abae1d940eafe0697512a0325494b02ab42",
    file_hashes={
        ".gitattributes": "34448b82c17d60fec9b65b1f093c115ddbaadc04beb1b0140b6bfed2e012a930",
        "LICENSE": "b8c4d7deccd236af023af1c88c4d4e8f0fc2f41914e0fb23a3ec9678fb5a8456",
        "README.md": "d6c5b77a660577f6e18021defccd835bdc93a8c6538f5a479d597f3e94288abf",
        "added_tokens.json": "f59f889088e0fe21c523e7cf121bb6dca3b0bb148cb7159fbb4572c74dfc5644",
        "chat_template.jinja": "2f27812dab7f333e471884e0c803d807f11953d5453140dfb1aaba234f872bc8",
        "config.json": "ce7f4565f8b1db78532ad5d1b9ebe55c2139d49bd4cb04778b580a08a598f171",
        "configuration_paddleocr_vl.py": "753dd93654c3a9c8c85a3eaee1e3092dd12591b0f2dce0305e1abfb7a41ff160",
        "generation_config.json": "a6701d78ab3b4d972307cdec3b69d4c13f46e0d5140514f50ab7d84259324b94",
        "image_processing_paddleocr_vl.py": "a4fa521b9cb16e207f94b7f2d16427771776dfc634420d319fc4916ee58049ec",
        "inference.yml": "1587aece2d6442366efce34161d5f7d5f67f09ebfbf043168e5fade892c2780e",
        "model.safetensors": "85a479d506a11e724e7285d395c551be69f41dbc16b6342d3cacfb189aed71db",
        "modeling_paddleocr_vl.py": "c5013dff57ca8b87dc1de64d0fd839a44313de09d230a4fb2d08289d2cad5111",
        "preprocessor_config.json": "111872ab1e8bb7fd040ac5087bfced7ab8f011f02139b088cba294964c3b1d0e",
        "processing_paddleocr_vl.py": "e29cb1e5f275f2bd3ce051bd5c9983a33894e693b2823a0e13d4c07c8c4f9e13",
        "processor_config.json": "1568858960a9760c54431dae693a6152e601ff55cdf6d2eab97a4a99958faea0",
        "special_tokens_map.json": "d3a125c03103deb2acaf7730791bdbbf196f620e5a2213b664511ff9b4b25bab",
        "tokenizer.json": "c8a215a59183d0d0781adc33bacd3ce6162716f7fd568fb30234a74d69803a7d",
        "tokenizer.model": "34ef7db83df785924fb83d7b887b6e822a031c56e15cff40aaf9b982988180df",
        "tokenizer_config.json": "1f979337347cc0cb72a6282d8a23ed183539aa81a87a906f022aee2bab83c7c5",
    },
)
DEFAULT_GGUF_RUNTIME_BUNDLE = PinnedSnapshotBundle(
    repo_id=DEFAULT_GGUF_MODEL_ID,
    revision="160d75aebaf1c56c6bd3b8b195e14d2a2b9b52a2",
    file_hashes={
        DEFAULT_GGUF_MMPROJ_FILENAME: "7562bdda11508e21e988791409a01b2e65a7e7dd97d8ecd5baec475ec76ab567",
        DEFAULT_GGUF_FILENAME: "01583c92c074f87c87b6b79f40097848fdc79c752eb312dd77dfed4af61414ac",
    },
)
CPT_FLEX_BUNDLE = PinnedSnapshotBundle(
    repo_id="muscgab/manga-ocr-base-CPT-flex",
    revision="9cc15742f8dc37cb5222a6569839bc774dfc0392",
    file_hashes={
        "config.json": "f155e8eb46b9adfe7d4465afd665fbe156fbdc4357dae4bebe626cdabe90c25a",
        "model.safetensors": "d2f507aead9c9dd9fd02660d2825363edd36aba6ba1bbf6b387519f153f69ef0",
        "nar_vocabulary_6817.json": "9f1059427b54216c869dbf1244157f86bef74b1a0061c46a6001402c6f0c1dbf",
    },
)
DETECTOR_GGUF_BUNDLE = PinnedSnapshotBundle(
    repo_id=DETECTOR_GGUF_MODEL_ID,
    revision="511b09642bb324401f15f97cc23bc67e8f0a291d",
    file_hashes={
        DETECTOR_GGUF_MMPROJ_FILENAME: "204d757d7610d9b3faab10d506d69e5b244e32bf765e2bab2d0167e65e0a058a",
        DETECTOR_GGUF_FILENAME: "f3ae46ec885050acf4b3d31944431e1fd90d50664fb09126af4a3c050ba14ee8",
    },
)
DEFAULT_QWEN_CORRECTOR_BUNDLE = PinnedSnapshotBundle(
    repo_id=DEFAULT_QWEN_CORRECTOR_MODEL_ID,
    revision="3260a77d6f04ad2a5b227b1915b6a1d148140fad",
    file_hashes={
        DEFAULT_QWEN_CORRECTOR_MODEL_FILENAME: "df7f699db92f4950ec820c89925eb40d912ea6a4c3f0388610b37ffe8a9421e6",
        "UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00002-of-00002.gguf": "419b93856e79a6f2338160d98d3b6b75042c57786af92c3010405b7b808dc4b4",
        DEFAULT_QWEN_CORRECTOR_MMPROJ_FILENAME: "db3ccef727493272bd338ca87a3e186caaf5fe442118de1c561f7e07ac15a70e",
    },
)


def default_hf_cache_dir() -> Path:
    """Use the Hub library's effective cache setting (read at import time)."""
    from huggingface_hub.constants import HF_HUB_CACHE

    return Path(HF_HUB_CACHE).expanduser().absolute()


def is_default_pinned_hf_model(model_id: str) -> bool:
    return model_id == DEFAULT_HF_MODEL_BUNDLE.repo_id


def is_default_pinned_gguf_model(model_id: str) -> bool:
    return model_id == DEFAULT_GGUF_RUNTIME_BUNDLE.repo_id


def is_default_pinned_qwen_bundle(
    *, model_id: str, model_filename: str, mmproj_filename: str
) -> bool:
    return (
        model_id == DEFAULT_QWEN_CORRECTOR_BUNDLE.repo_id
        and model_filename == DEFAULT_QWEN_CORRECTOR_MODEL_FILENAME
        and mmproj_filename == DEFAULT_QWEN_CORRECTOR_MMPROJ_FILENAME
    )


def _bundle_for(model_id: str) -> PinnedSnapshotBundle | None:
    return next(
        (
            bundle
            for bundle in (
                DEFAULT_HF_MODEL_BUNDLE,
                RUBY_HF_MODEL_BUNDLE,
                DEFAULT_GGUF_RUNTIME_BUNDLE,
                DETECTOR_GGUF_BUNDLE,
                CPT_FLEX_BUNDLE,
                DEFAULT_QWEN_CORRECTOR_BUNDLE,
            )
            if bundle.repo_id == model_id
        ),
        None,
    )


def _setup_command(model_id: str) -> str:
    if model_id in (DEFAULT_GGUF_MODEL_ID, DETECTOR_GGUF_MODEL_ID, CPT_FLEX_BUNDLE.repo_id):
        return "istots setup"
    if model_id == DEFAULT_QWEN_CORRECTOR_MODEL_ID:
        return "istots setup --with-qwen-corrector"
    if model_id in (DEFAULT_MODEL_ID, RUBY_HF_MODEL_ID):
        return "istots setup --with-hf-fallback"
    return f"istots setup --with-hf-fallback --model-id {model_id}"


def _sha256_path(path: Path) -> str:
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def _verify_pinned_snapshot_files(
    *, target: Path, bundle: PinnedSnapshotBundle
) -> dict[str, Path]:
    paths = {}
    for filename, expected in bundle.file_hashes.items():
        path = target / filename
        if not path.is_file():
            raise RuntimeError(f"pinned setup file missing after download: {path}")
        actual = _sha256_path(path)
        if actual != expected:
            raise RuntimeError(
                f"pinned setup file failed hash check for {filename}: expected {expected}, got {actual}. Run `{_setup_command(bundle.repo_id)} --force` to repair."
            )
        paths[filename] = path
    return paths


def _download_snapshot(
    *,
    repo_id: str,
    revision: str | None = None,
    allow_patterns: list[str] | None = None,
    force: bool = False,
    cancel_callback: Callable[[], None] | None = None,
) -> Path:
    from huggingface_hub import snapshot_download

    if Path(repo_id).expanduser().exists():
        raise RuntimeError(
            "setup model_id must be a Hugging Face repo ID, not an existing local path"
        )
    _invoke_cancel_callback(cancel_callback)
    # The Hub owns locking, incomplete downloads, and cache layout. Never delete
    # shared repositories or write application markers inside snapshots.
    target = Path(
        snapshot_download(
            repo_id=repo_id,
            revision=revision,
            allow_patterns=allow_patterns,
            force_download=force,
        )
    ).absolute()
    _invoke_cancel_callback(cancel_callback)
    return target


def _download_pinned_bundle(
    *,
    bundle: PinnedSnapshotBundle,
    force: bool = False,
    cancel_callback: Callable[[], None] | None = None,
) -> tuple[Path, dict[str, Path]]:
    if not bundle.revision.strip():
        raise RuntimeError(
            f"pinned setup bundle is missing a revision for {bundle.repo_id}"
        )
    target = _download_snapshot(
        repo_id=bundle.repo_id,
        revision=bundle.revision,
        allow_patterns=list(bundle.file_hashes),
        force=force,
        cancel_callback=cancel_callback,
    )
    return target, _verify_pinned_snapshot_files(target=target, bundle=bundle)


def resolve_local_model_path(model_id: str, *, setup_command: str | None = None) -> Path:
    direct = Path(model_id).expanduser()
    if direct.exists():
        return direct.resolve()
    from huggingface_hub import snapshot_download
    from huggingface_hub.errors import LocalEntryNotFoundError

    bundle = _bundle_for(model_id)
    try:
        target = Path(
            snapshot_download(
                repo_id=model_id,
                revision=bundle.revision if bundle else None,
                local_files_only=True,
            )
        ).absolute()
    except LocalEntryNotFoundError as exc:
        raise RuntimeError(
            f"Model is not available locally in {default_hf_cache_dir()}: {model_id}. "
            f"Run `{setup_command or _setup_command(model_id)}` first."
        ) from exc
    if bundle:
        missing = [name for name in bundle.file_hashes if not (target / name).is_file()]
        if missing:
            raise RuntimeError(
                f"Model cache is incomplete for {model_id}: {', '.join(missing)}. "
                f"Run `{setup_command or _setup_command(model_id)}`."
            )
    return target


def ensure_local_model(model_id: str) -> Path:
    path = resolve_local_model_path(model_id)
    if not (path / "config.json").is_file():
        raise RuntimeError(
            f"Model is not available locally: {path}. Run `istots setup --with-hf-fallback --model-id {model_id}` first."
        )
    return path


def download_model(
    model_id: str,
    *,
    force: bool = False,
    cancel_callback: Callable[[], None] | None = None,
) -> Path:
    if model_id in (DEFAULT_MODEL_ID, RUBY_HF_MODEL_ID):
        return _download_pinned_bundle(
            bundle=DEFAULT_HF_MODEL_BUNDLE if model_id == DEFAULT_MODEL_ID else RUBY_HF_MODEL_BUNDLE,
            force=force,
            cancel_callback=cancel_callback,
        )[0]
    return _download_snapshot(
        repo_id=model_id, force=force, cancel_callback=cancel_callback
    )


def _download_snapshot_files(
    *,
    model_id: str,
    required_filenames: tuple[str, ...],
    force: bool = False,
    cancel_callback: Callable[[], None] | None = None,
) -> tuple[Path, tuple[Path, ...]]:
    target = _download_snapshot(
        repo_id=model_id,
        allow_patterns=[*required_filenames, "LICENSE*", "README*", "*.json"],
        force=force,
        cancel_callback=cancel_callback,
    )
    paths = tuple(target / name for name in required_filenames)
    for path in paths:
        if not path.is_file():
            raise RuntimeError(f"required file missing after setup: {path}")
    return target, paths


def download_gguf_runtime_assets(
    *,
    model_id: str = DEFAULT_GGUF_MODEL_ID,
    force: bool = False,
    cancel_callback: Callable[[], None] | None = None,
) -> tuple[Path, Path, Path]:
    if model_id == DETECTOR_GGUF_MODEL_ID:
        target, paths = _download_pinned_bundle(
            bundle=DETECTOR_GGUF_BUNDLE, force=force, cancel_callback=cancel_callback
        )
        return target, paths[DETECTOR_GGUF_FILENAME], paths[DETECTOR_GGUF_MMPROJ_FILENAME]
    if is_default_pinned_gguf_model(model_id):
        target, resolved_paths = _download_pinned_bundle(
            bundle=DEFAULT_GGUF_RUNTIME_BUNDLE,
            force=force,
            cancel_callback=cancel_callback,
        )
        return (
            target,
            resolved_paths[DEFAULT_GGUF_FILENAME],
            resolved_paths[DEFAULT_GGUF_MMPROJ_FILENAME],
        )

    target, paths = _download_snapshot_files(
        model_id=model_id,
        required_filenames=(
            DEFAULT_GGUF_FILENAME,
            DEFAULT_GGUF_MMPROJ_FILENAME,
        ),
        force=force,
        cancel_callback=cancel_callback,
    )
    model_path, mmproj_path = paths
    return target, model_path, mmproj_path


def download_qwen_corrector_assets(
    *,
    model_id: str = DEFAULT_QWEN_CORRECTOR_MODEL_ID,
    model_filename: str = DEFAULT_QWEN_CORRECTOR_MODEL_FILENAME,
    mmproj_filename: str = DEFAULT_QWEN_CORRECTOR_MMPROJ_FILENAME,
    force: bool = False,
    cancel_callback: Callable[[], None] | None = None,
) -> tuple[Path, Path, Path]:
    if is_default_pinned_qwen_bundle(
        model_id=model_id,
        model_filename=model_filename,
        mmproj_filename=mmproj_filename,
    ):
        target, resolved_paths = _download_pinned_bundle(
            bundle=DEFAULT_QWEN_CORRECTOR_BUNDLE,
            force=force,
            cancel_callback=cancel_callback,
        )
        return (
            target,
            resolved_paths[DEFAULT_QWEN_CORRECTOR_MODEL_FILENAME],
            resolved_paths[DEFAULT_QWEN_CORRECTOR_MMPROJ_FILENAME],
        )

    target, paths = _download_snapshot_files(
        model_id=model_id,
        required_filenames=(model_filename, mmproj_filename),
        force=force,
        cancel_callback=cancel_callback,
    )
    model_path, mmproj_path = paths
    return target, model_path, mmproj_path


def ensure_local_qwen_corrector_assets(
    *,
    model_id: str = DEFAULT_QWEN_CORRECTOR_MODEL_ID,
    model_filename: str = DEFAULT_QWEN_CORRECTOR_MODEL_FILENAME,
    mmproj_filename: str = DEFAULT_QWEN_CORRECTOR_MMPROJ_FILENAME,
) -> tuple[Path, Path]:
    target = resolve_local_model_path(model_id=model_id)
    # llama.cpp locates sibling shards by the snapshot filename.
    model_path = (target / model_filename).absolute()
    mmproj_path = (target / mmproj_filename).resolve()
    missing_paths = [path for path in (model_path, mmproj_path) if not path.exists()]
    if missing_paths:
        raise RuntimeError(
            "Local Qwen corrector assets are not available. "
            "Run `istots setup --with-qwen-corrector` or pass explicit "
            "`--corrector-model-path` and `--corrector-mmproj-path` values."
        )
    return model_path, mmproj_path


def setup_default_runtime_assets(
    *,
    hf_model_id: str = DEFAULT_MODEL_ID,
    gguf_model_id: str = DEFAULT_GGUF_MODEL_ID,
    with_hf_fallback: bool = False,
    with_qwen_corrector: bool = False,
    qwen_corrector_model_id: str = DEFAULT_QWEN_CORRECTOR_MODEL_ID,
    qwen_corrector_model_filename: str = DEFAULT_QWEN_CORRECTOR_MODEL_FILENAME,
    qwen_corrector_mmproj_filename: str = DEFAULT_QWEN_CORRECTOR_MMPROJ_FILENAME,
    force: bool = False,
    support_dir: Path | None = None,
    gguf_py_base_url: str | None = None,
    gguf_source_mode: str = "auto",
    min_pixels: int = 32768,
    derived_mmproj_output_path: Path | None = None,
    cancel_callback: Callable[[], None] | None = None,
) -> SetupArtifacts:
    from istots.llama_mmproj import materialize_mmproj

    if not with_hf_fallback and not is_default_pinned_hf_model(hf_model_id):
        raise RuntimeError(
            "Custom HF fallback model ids require `with_hf_fallback=True`."
        )

    append_runtime_diagnostic_event(
        "setup_assets_begin",
        hf_model_id=hf_model_id,
        gguf_model_id=gguf_model_id,
        with_hf_fallback=with_hf_fallback,
        with_qwen_corrector=with_qwen_corrector,
        force=force,
        min_pixels=min_pixels,
    )
    try:
        hf_model_dir: Path | None = None
        if with_hf_fallback:
            _invoke_cancel_callback(cancel_callback)
            append_runtime_diagnostic_event(
                "setup_assets_hf_start",
                hf_model_id=hf_model_id,
            )
            hf_model_dir = download_model(
                model_id=hf_model_id,
                force=force,
                cancel_callback=cancel_callback,
            )
            if hf_model_id != RUBY_HF_MODEL_ID:
                _download_pinned_bundle(
                    bundle=RUBY_HF_MODEL_BUNDLE, force=force, cancel_callback=cancel_callback
                )
            append_runtime_diagnostic_event(
                "setup_assets_hf_complete",
                hf_model_dir=hf_model_dir,
            )
        _invoke_cancel_callback(cancel_callback)
        append_runtime_diagnostic_event(
            "setup_assets_gguf_start",
            gguf_model_id=gguf_model_id,
        )
        gguf_model_dir, gguf_model_path, gguf_mmproj_path = (
            download_gguf_runtime_assets(
                model_id=gguf_model_id,
                force=force,
                cancel_callback=cancel_callback,
            )
        )
        append_runtime_diagnostic_event(
            "setup_assets_gguf_complete",
            gguf_model_dir=gguf_model_dir,
            gguf_model_path=gguf_model_path,
            gguf_mmproj_path=gguf_mmproj_path,
        )
        _invoke_cancel_callback(cancel_callback)
        download_gguf_runtime_assets(
            model_id=DETECTOR_GGUF_MODEL_ID, force=force, cancel_callback=cancel_callback
        )
        _download_pinned_bundle(bundle=CPT_FLEX_BUNDLE, force=force, cancel_callback=cancel_callback)
        derived_output_path = (
            derived_mmproj_output_path
            or resolve_derived_mmproj_output_path(
                base_mmproj=gguf_mmproj_path,
                min_pixels=min_pixels,
            )
        )
        append_runtime_diagnostic_event(
            "setup_assets_mmproj_start",
            base_mmproj=gguf_mmproj_path,
            output_path=derived_output_path,
            gguf_source_mode=gguf_source_mode,
            min_pixels=min_pixels,
        )
        derived_mmproj_path = materialize_mmproj(
            base_mmproj=gguf_mmproj_path,
            output_path=derived_output_path,
            min_pixels=min_pixels,
            support_dir=support_dir,
            gguf_py_base_url=gguf_py_base_url,
            gguf_source_mode=gguf_source_mode,
            force=force,
        )
        append_runtime_diagnostic_event(
            "setup_assets_mmproj_complete",
            derived_mmproj_path=derived_mmproj_path,
        )
        qwen_corrector_dir: Path | None = None
        qwen_corrector_model_path: Path | None = None
        qwen_corrector_mmproj_path: Path | None = None
        if with_qwen_corrector:
            _invoke_cancel_callback(cancel_callback)
            append_runtime_diagnostic_event(
                "setup_assets_qwen_start",
                qwen_corrector_model_id=qwen_corrector_model_id,
                qwen_corrector_model_filename=qwen_corrector_model_filename,
                qwen_corrector_mmproj_filename=qwen_corrector_mmproj_filename,
            )
            (
                qwen_corrector_dir,
                qwen_corrector_model_path,
                qwen_corrector_mmproj_path,
            ) = download_qwen_corrector_assets(
                model_id=qwen_corrector_model_id,
                model_filename=qwen_corrector_model_filename,
                mmproj_filename=qwen_corrector_mmproj_filename,
                force=force,
                cancel_callback=cancel_callback,
            )
            append_runtime_diagnostic_event(
                "setup_assets_qwen_complete",
                qwen_corrector_dir=qwen_corrector_dir,
                qwen_corrector_model_path=qwen_corrector_model_path,
                qwen_corrector_mmproj_path=qwen_corrector_mmproj_path,
            )
        artifacts = SetupArtifacts(
            hf_model_dir=hf_model_dir,
            gguf_model_dir=gguf_model_dir,
            gguf_model_path=gguf_model_path,
            gguf_mmproj_path=gguf_mmproj_path,
            gguf_mmproj_minpix32768_path=derived_mmproj_path,
            qwen_corrector_dir=qwen_corrector_dir,
            qwen_corrector_model_path=qwen_corrector_model_path,
            qwen_corrector_mmproj_path=qwen_corrector_mmproj_path,
        )
        append_runtime_diagnostic_event(
            "setup_assets_complete",
            artifacts={
                "hf_model_dir": artifacts.hf_model_dir,
                "gguf_model_dir": artifacts.gguf_model_dir,
                "gguf_model_path": artifacts.gguf_model_path,
                "gguf_mmproj_path": artifacts.gguf_mmproj_path,
                "gguf_mmproj_minpix32768_path": artifacts.gguf_mmproj_minpix32768_path,
                "qwen_corrector_dir": artifacts.qwen_corrector_dir,
                "qwen_corrector_model_path": artifacts.qwen_corrector_model_path,
                "qwen_corrector_mmproj_path": artifacts.qwen_corrector_mmproj_path,
            },
        )
        return artifacts
    except Exception as exc:
        append_runtime_diagnostic_event(
            "setup_assets_error",
            error_type=type(exc).__name__,
            error=str(exc),
        )
        raise


def _invoke_cancel_callback(cancel_callback: Callable[[], None] | None) -> None:
    if cancel_callback is None:
        return
    cancel_callback()
