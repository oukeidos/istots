from __future__ import annotations

from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from contextlib import ExitStack, contextmanager
from collections import Counter
import difflib
import faulthandler
import logging
import multiprocessing
import os
import re
from tempfile import TemporaryDirectory
import traceback
from dataclasses import dataclass, replace
from datetime import timedelta
from pathlib import Path
import threading
import time
from typing import Any, Callable, Iterator, TypeVar

from PIL import Image

from istots.anchor_merge import apply_union_anchor_merge, build_focus_context
from istots.corrector import (
    GeminiRequestFailedError,
    LOCAL_QWEN_CTX_SIZE,
    LOCAL_QWEN_MAX_NEW_TOKENS,
    STRICT_OCR_V1_PROMPT,
    ConservativeCorrectionRecord,
    CorrectorConfig,
    CorrectorMode,
    corrector_name_for_config,
    corrector_prompt_for_shape,
    request_gemini_correction,
    write_correction_records,
)
from istots.detector import HybridDetectorRecord, detector_comparison_key, write_hybrid_detector_records
from istots.device import resolve_hf_device
from istots.furigana_mask import build_furigana_masks
from istots.llama_runtime import DEFAULT_ROLE_PORTS, LlamaServerRole
from istots.model_store import DEFAULT_MODEL_ID, DETECTOR_GGUF_MODEL_ID, RUBY_HF_MODEL_ID, ensure_local_model
from istots.ocr.cpt_backend import cpt_flex_backend
from istots.ocr import (
    LOCAL_PADDLE_CTX_SIZE,
    OCRBackendConfig,
    OCREngine,
    PaddleOCRVLRuntimeOverrides,
    Qwen35RuntimeOverrides,
    ResolvedLlamaRuntimeOverrides,
    create_ocr_backend,
    normalize_ocr_engine,
)
from istots.srt_writer import SubtitleEntry, write_srt
from istots.sup_reader import iter_sup_window_frames, release_parser_predecode_workers
from istots.text_diff import DEFAULT_TEXT_DIFF_PROFILE, assess_difference

logger = logging.getLogger(__name__)
_RUBY_TAG = re.compile(r"</?(?:ruby|rt)(?=[\s/>])", re.IGNORECASE)
TALL_SUBTITLE_RATIO_THRESHOLD = 2.0
HF_FAST_MIN_PIXELS = 32768
KANJI_FAMILY_MIN_COUNT = 2
MAX_FAMILY_AGREEMENT_ROWS_PER_SUPPORT_ROW = 10
_PREPARED_INPUT_SUBPROCESS_ENV = "ISTOTS_PREPARE_OCR_INPUTS_IN_SUBPROCESS"
_PREPARED_INPUT_SPILL_FORMAT_ENV = "ISTOTS_PREPARED_INPUT_SPILL_FORMAT"
_PREPARED_INPUT_SUBPROCESS_TIMEOUT_ENV = "ISTOTS_PREPARED_INPUT_SUBPROCESS_TIMEOUT_SEC"
DEFAULT_PREPARED_INPUT_SUBPROCESS_TIMEOUT_SEC = 300.0
_PREPARED_INPUT_SUBPROCESS_POLL_SEC = 0.25
_PREPARED_INPUT_SUBPROCESS_REAP_TIMEOUT_SEC = 1.0
_PREPARED_INPUT_SUBPROCESS_FAULT_DUMP_FILENAME = "prepared-input-worker-timeout.traceback.txt"
_T = TypeVar("_T")


@dataclass
class ConversionResult:
    output_srt: Path
    processed_count: int
    written_count: int
    device_used: str
    detector_record_count: int = 0
    correction_record_count: int = 0
    correction_applied_count: int = 0
    correction_fallback_count: int = 0
    ruby_unresolved_count: int = 0


@dataclass(frozen=True)
class ConversionProgressEvent:
    phase: str
    elapsed_sec: float
    branch_label: str | None = None
    role: str | None = None
    total_rows: int | None = None
    wide_total_rows: int | None = None
    tall_total_rows: int | None = None
    wide_total_unique: int | None = None
    tall_total_unique: int | None = None
    branch_total_rows: int | None = None
    branch_processed_rows: int | None = None
    branch_total_unique: int | None = None
    branch_processed_unique: int | None = None
    output_rows: int | None = None


@dataclass
class _WindowTextSegment:
    start: timedelta
    end: timedelta
    text: str
    window_id: int
    left: int
    top: int
    right: int
    bottom: int


@dataclass(frozen=True)
class _PreparedOCRInput:
    index: int
    raw_index: int
    window_id: int
    left: int
    top: int
    right: int
    bottom: int
    start: timedelta
    end: timedelta
    image_width: int
    image_height: int
    image_mode: str
    image: Image.Image | None
    image_path: Path | None = None


@dataclass(frozen=True)
class _PreparedOCRRecognitionPlan:
    prepared_inputs: list[_PreparedOCRInput]
    unique_inputs: list[_PreparedOCRInput]
    item_to_unique_index: list[int]
    unique_group_sizes: list[int]

    @property
    def total_rows(self) -> int:
        return sum(self.unique_group_sizes)

    @property
    def total_unique(self) -> int:
        return len(self.unique_inputs)


@dataclass(frozen=True)
class _PreparedInputWorkerRequest:
    input_sup: str
    max_items: int | None
    enable_furigana_mask: bool
    spill_dir: str
    fault_dump_path: str
    fault_dump_delay_sec: float


@dataclass(frozen=True)
class _PreparedInputWorkerEnvelope:
    kind: str
    stage: str
    pid: int
    payload: list[_PreparedOCRInput] | None = None
    error_type: str = ""
    message: str = ""
    traceback_text: str = ""


class PreparedInputSubprocessError(RuntimeError):
    def __init__(
        self,
        summary: str,
        *,
        input_sup: Path,
        stage: str = "",
        pid: int | None = None,
        exitcode: int | None = None,
        elapsed_sec: float | None = None,
        timeout_sec: float | None = None,
        error_type: str = "",
        child_message: str = "",
        traceback_text: str = "",
        fault_dump_text: str = "",
    ) -> None:
        self.summary = summary
        self.input_sup = input_sup
        self.stage = stage
        self.pid = pid
        self.exitcode = exitcode
        self.elapsed_sec = elapsed_sec
        self.timeout_sec = timeout_sec
        self.error_type = error_type
        self.child_message = child_message
        self.traceback_text = traceback_text
        self.fault_dump_text = fault_dump_text
        super().__init__(self._build_message())

    def _build_message(self) -> str:
        lines = [self.summary]
        context = [f"input={self.input_sup}"]
        if self.stage:
            context.append(f"stage={self.stage}")
        if self.pid is not None and self.pid > 0:
            context.append(f"pid={self.pid}")
        if self.exitcode is not None:
            context.append(f"exit={self.exitcode}")
        if self.elapsed_sec is not None:
            context.append(f"elapsed={self.elapsed_sec:.2f}s")
        if self.timeout_sec is not None:
            context.append(f"timeout={self.timeout_sec:.2f}s")
        lines.append("context: " + " ".join(context))
        if self.error_type or self.child_message:
            child_summary = ": ".join(
                part for part in (self.error_type, self.child_message) if part
            )
            lines.append(f"child error: {child_summary}")
        if self.traceback_text:
            lines.append("child traceback:")
            lines.append(self.traceback_text.rstrip())
        if self.fault_dump_text:
            lines.append("child fault dump:")
            lines.append(self.fault_dump_text.rstrip())
        return "\n".join(lines)


class ConversionCancelledError(RuntimeError):
    pass


def _raise_if_conversion_cancelled(
    cancel_event: threading.Event | None,
    *,
    stage: str,
) -> None:
    if cancel_event is not None and cancel_event.is_set():
        raise ConversionCancelledError(f"conversion cancelled during {stage}")


@contextmanager
def _cancellable_request(cancel_event: threading.Event | None, *, stage: str) -> Iterator[None]:
    """Report a stop requested during a blocking call even if the call also failed."""
    _raise_if_conversion_cancelled(cancel_event, stage=stage)
    try:
        yield
    except Exception:
        _raise_if_conversion_cancelled(cancel_event, stage=stage)
        raise
    _raise_if_conversion_cancelled(cancel_event, stage=stage)


@dataclass(frozen=True)
class _GeminiCorrectionOutcome:
    corrector_text: str
    prompt_style: str
    reasoning_content: str
    status: str
    error_message: str = ""


@dataclass(frozen=True)
class _KanjiFamilyCandidateStats:
    family: str
    support_rows: int
    pure_rows: int
    mixed_rows: int
    agreement_rows: int


def _exact_image_identity_key(image: Image.Image) -> tuple[str, tuple[int, int], bytes]:
    return (image.mode, image.size, image.tobytes())


def _prepared_image(prepared: _PreparedOCRInput) -> Image.Image:
    if prepared.image is not None:
        return prepared.image
    if prepared.image_path is None:
        raise RuntimeError("prepared OCR input is missing both in-memory image and image_path")
    with Image.open(prepared.image_path) as image:
        if image.mode == prepared.image_mode:
            return image.copy()
        return image.convert(prepared.image_mode)


def _prepared_identity_key(prepared: _PreparedOCRInput) -> Any:
    if prepared.image_path is not None:
        return ("disk", prepared.image_mode, prepared.image_width, prepared.image_height, str(prepared.image_path))
    if prepared.image is None:
        raise RuntimeError("prepared OCR input is missing both in-memory image and image_path")
    return ("memory", _exact_image_identity_key(prepared.image))


def _prepared_aspect_ratio(prepared: _PreparedOCRInput) -> float:
    if prepared.image_width <= 0:
        return 0.0
    return float(prepared.image_height) / float(prepared.image_width)


def _prepared_is_tall(prepared: _PreparedOCRInput) -> bool:
    return _prepared_aspect_ratio(prepared) >= TALL_SUBTITLE_RATIO_THRESHOLD


def _build_prepared_recognition_plan(
    prepared_inputs: list[_PreparedOCRInput],
) -> _PreparedOCRRecognitionPlan:
    key_to_unique_index: dict[Any, int] = {}
    unique_inputs: list[_PreparedOCRInput] = []
    item_to_unique_index: list[int] = []
    unique_group_sizes: list[int] = []

    for item in prepared_inputs:
        key = _prepared_identity_key(item)
        unique_index = key_to_unique_index.get(key)
        if unique_index is None:
            unique_index = len(unique_inputs)
            key_to_unique_index[key] = unique_index
            unique_inputs.append(item)
            unique_group_sizes.append(0)
        unique_group_sizes[unique_index] += 1
        item_to_unique_index.append(unique_index)

    return _PreparedOCRRecognitionPlan(
        prepared_inputs=prepared_inputs,
        unique_inputs=unique_inputs,
        item_to_unique_index=item_to_unique_index,
        unique_group_sizes=unique_group_sizes,
    )


def _prepare_inputs_in_subprocess_enabled(explicit: bool | None = None) -> bool:
    if explicit is not None:
        return explicit
    raw = os.getenv(_PREPARED_INPUT_SUBPROCESS_ENV)
    if raw is None:
        return True
    return raw.strip().lower() not in {"", "0", "false", "no"}


def _emit_conversion_progress(
    progress_callback: Callable[[ConversionProgressEvent], None] | None,
    *,
    started_at: float,
    phase: str,
    branch_label: str | None = None,
    role: str | None = None,
    total_rows: int | None = None,
    wide_total_rows: int | None = None,
    tall_total_rows: int | None = None,
    wide_total_unique: int | None = None,
    tall_total_unique: int | None = None,
    branch_total_rows: int | None = None,
    branch_processed_rows: int | None = None,
    branch_total_unique: int | None = None,
    branch_processed_unique: int | None = None,
    output_rows: int | None = None,
) -> None:
    if progress_callback is None:
        return
    progress_callback(
        ConversionProgressEvent(
            phase=phase,
            elapsed_sec=max(0.0, time.monotonic() - started_at),
            branch_label=branch_label,
            role=role,
            total_rows=total_rows,
            wide_total_rows=wide_total_rows,
            tall_total_rows=tall_total_rows,
            wide_total_unique=wide_total_unique,
            tall_total_unique=tall_total_unique,
            branch_total_rows=branch_total_rows,
            branch_processed_rows=branch_processed_rows,
            branch_total_unique=branch_total_unique,
            branch_processed_unique=branch_processed_unique,
            output_rows=output_rows,
        )
    )


def _prepared_input_subprocess_timeout_sec(explicit: float | None = None) -> float:
    if explicit is not None:
        value = explicit
    else:
        raw = os.getenv(_PREPARED_INPUT_SUBPROCESS_TIMEOUT_ENV)
        value = DEFAULT_PREPARED_INPUT_SUBPROCESS_TIMEOUT_SEC if raw is None else float(raw)
    if value <= 0:
        raise ValueError(
            f"prepared-input subprocess timeout must be > 0 seconds, got {value!r}"
        )
    return value


def _prepared_input_fault_dump_delay_sec(timeout_sec: float) -> float:
    margin = min(1.0, max(0.01, timeout_sec / 10.0))
    return max(0.01, timeout_sec - margin)


def _prepared_input_spill_encoding() -> tuple[str, str, dict[str, Any]]:
    raw = os.getenv(_PREPARED_INPUT_SPILL_FORMAT_ENV, "png").strip().lower()
    if raw in {"", "png", "png-default"}:
        return ".png", "PNG", {}
    if raw in {"png-fast", "png0"}:
        return ".png", "PNG", {"compress_level": 0, "optimize": False}
    if raw == "bmp":
        return ".bmp", "BMP", {}
    raise ValueError(
        f"unsupported prepared input spill format: {raw!r}; expected one of 'png', 'png-fast', 'bmp'"
    )


def _spill_prepared_inputs_to_directory(
    prepared_inputs: list[_PreparedOCRInput],
    *,
    output_dir: Path,
) -> list[_PreparedOCRInput]:
    output_dir.mkdir(parents=True, exist_ok=True)
    identity_to_path: dict[tuple[str, tuple[int, int], bytes], Path] = {}
    spilled_inputs: list[_PreparedOCRInput] = []
    suffix, image_format, save_kwargs = _prepared_input_spill_encoding()

    for item in prepared_inputs:
        if item.image is None:
            raise RuntimeError("prepared OCR input already spilled before disk materialization")
        identity = _exact_image_identity_key(item.image)
        image_path = identity_to_path.get(identity)
        if image_path is None:
            image_path = output_dir / f"{len(identity_to_path):06d}{suffix}"
            item.image.save(image_path, format=image_format, **save_kwargs)
            identity_to_path[identity] = image_path
        spilled_inputs.append(replace(item, image=None, image_path=image_path))

    return spilled_inputs


def _prepare_ocr_inputs_worker_entry(
    request: _PreparedInputWorkerRequest,
    connection: Any,
) -> None:
    stage = "collect"
    pid = os.getpid()
    fault_dump_handle = None
    try:
        fault_dump_path = Path(request.fault_dump_path)
        fault_dump_path.parent.mkdir(parents=True, exist_ok=True)
        fault_dump_handle = fault_dump_path.open("w", encoding="utf-8")
        faulthandler.dump_traceback_later(
            request.fault_dump_delay_sec,
            repeat=False,
            file=fault_dump_handle,
        )
        prepared_inputs = _collect_prepared_ocr_inputs_inprocess(
            Path(request.input_sup),
            max_items=request.max_items,
            enable_furigana_mask=request.enable_furigana_mask,
            verbose=False,
        )
        stage = "spill"
        connection.send(
            _PreparedInputWorkerEnvelope(
                kind="ok",
                stage=stage,
                pid=pid,
                payload=_spill_prepared_inputs_to_directory(
                    prepared_inputs,
                    output_dir=Path(request.spill_dir),
                ),
            )
        )
    except Exception as exc:  # pragma: no cover - exercised through parent wrapper
        try:
            connection.send(
                _PreparedInputWorkerEnvelope(
                    kind="error",
                    stage=stage,
                    pid=pid,
                    error_type=type(exc).__name__,
                    message=str(exc),
                    traceback_text=traceback.format_exc(),
                )
            )
        except Exception:
            pass
    finally:  # pragma: no branch
        try:
            faulthandler.cancel_dump_traceback_later()
        except RuntimeError:
            pass
        if fault_dump_handle is not None:
            fault_dump_handle.close()
        connection.close()


def _load_prepared_input_fault_dump(path: Path) -> str:
    if not path.exists():
        return ""
    try:
        return path.read_text(encoding="utf-8").rstrip()
    except OSError:
        return ""


def _stop_prepared_input_subprocess(process: Any) -> int | None:
    process.join(timeout=0)
    if process.exitcode is not None:
        return process.exitcode
    process.terminate()
    process.join(timeout=_PREPARED_INPUT_SUBPROCESS_REAP_TIMEOUT_SEC)
    if process.exitcode is not None:
        return process.exitcode
    kill = getattr(process, "kill", None)
    if callable(kill):
        kill()
    else:
        process.terminate()
    process.join(timeout=_PREPARED_INPUT_SUBPROCESS_REAP_TIMEOUT_SEC)
    return process.exitcode


def _reap_prepared_input_subprocess(process: Any) -> int | None:
    process.join(timeout=_PREPARED_INPUT_SUBPROCESS_REAP_TIMEOUT_SEC)
    if process.exitcode is not None:
        return process.exitcode
    return _stop_prepared_input_subprocess(process)


def _wait_for_prepared_input_worker_envelope(
    parent_conn: Any,
    process: Any,
    *,
    request: _PreparedInputWorkerRequest,
    timeout_sec: float,
    cancel_event: threading.Event | None = None,
) -> _PreparedInputWorkerEnvelope:
    started_at = time.monotonic()
    fault_dump_path = Path(request.fault_dump_path)

    while True:
        if cancel_event is not None and cancel_event.is_set():
            exitcode = _stop_prepared_input_subprocess(process)
            raise ConversionCancelledError(
                f"conversion cancelled during prepared-input collection: input={request.input_sup} "
                f"pid={process.pid} exit={exitcode}"
            )
        remaining_sec = (started_at + timeout_sec) - time.monotonic()
        if remaining_sec <= 0:
            exitcode = _stop_prepared_input_subprocess(process)
            raise PreparedInputSubprocessError(
                "prepared-input subprocess timed out before sending a terminal result",
                input_sup=Path(request.input_sup),
                pid=process.pid,
                exitcode=exitcode,
                elapsed_sec=time.monotonic() - started_at,
                timeout_sec=timeout_sec,
                fault_dump_text=_load_prepared_input_fault_dump(fault_dump_path),
            )

        if parent_conn.poll(min(_PREPARED_INPUT_SUBPROCESS_POLL_SEC, remaining_sec)):
            try:
                envelope = parent_conn.recv()
            except EOFError as exc:
                exitcode = _reap_prepared_input_subprocess(process)
                raise PreparedInputSubprocessError(
                    "prepared-input subprocess closed its result pipe before sending a terminal message",
                    input_sup=Path(request.input_sup),
                    pid=process.pid,
                    exitcode=exitcode,
                    elapsed_sec=time.monotonic() - started_at,
                    timeout_sec=timeout_sec,
                    fault_dump_text=_load_prepared_input_fault_dump(fault_dump_path),
                ) from exc
            if not isinstance(envelope, _PreparedInputWorkerEnvelope):
                exitcode = _reap_prepared_input_subprocess(process)
                raise PreparedInputSubprocessError(
                    "prepared-input subprocess sent an invalid terminal envelope",
                    input_sup=Path(request.input_sup),
                    pid=process.pid,
                    exitcode=exitcode,
                    elapsed_sec=time.monotonic() - started_at,
                    timeout_sec=timeout_sec,
                )
            exitcode = _reap_prepared_input_subprocess(process)
            if envelope.kind == "ok":
                if exitcode not in (None, 0):
                    raise PreparedInputSubprocessError(
                        "prepared-input subprocess exited unexpectedly after reporting success",
                        input_sup=Path(request.input_sup),
                        stage=envelope.stage,
                        pid=envelope.pid or process.pid,
                        exitcode=exitcode,
                        elapsed_sec=time.monotonic() - started_at,
                        timeout_sec=timeout_sec,
                    )
                return envelope
            if envelope.kind == "error":
                raise PreparedInputSubprocessError(
                    "prepared-input subprocess failed",
                    input_sup=Path(request.input_sup),
                    stage=envelope.stage,
                    pid=envelope.pid or process.pid,
                    exitcode=exitcode,
                    elapsed_sec=time.monotonic() - started_at,
                    timeout_sec=timeout_sec,
                    error_type=envelope.error_type,
                    child_message=envelope.message,
                    traceback_text=envelope.traceback_text,
                )
            raise PreparedInputSubprocessError(
                "prepared-input subprocess sent an unsupported terminal envelope kind",
                input_sup=Path(request.input_sup),
                stage=envelope.stage,
                pid=envelope.pid or process.pid,
                exitcode=exitcode,
                elapsed_sec=time.monotonic() - started_at,
                timeout_sec=timeout_sec,
            )

        process.join(timeout=0)
        if process.exitcode is not None:
            raise PreparedInputSubprocessError(
                "prepared-input subprocess exited before sending a terminal result",
                input_sup=Path(request.input_sup),
                pid=process.pid,
                exitcode=process.exitcode,
                elapsed_sec=time.monotonic() - started_at,
                timeout_sec=timeout_sec,
                fault_dump_text=_load_prepared_input_fault_dump(fault_dump_path),
            )


def _collect_prepared_ocr_inputs_via_subprocess(
    input_sup: Path,
    *,
    max_items: int | None,
    enable_furigana_mask: bool,
    verbose: bool,
    spill_dir: Path,
    timeout_sec: float | None = None,
    cancel_event: threading.Event | None = None,
) -> list[_PreparedOCRInput]:
    context = multiprocessing.get_context("spawn")
    resolved_timeout_sec = _prepared_input_subprocess_timeout_sec(timeout_sec)
    request = _PreparedInputWorkerRequest(
        input_sup=str(input_sup),
        max_items=max_items,
        enable_furigana_mask=enable_furigana_mask,
        spill_dir=str(spill_dir),
        fault_dump_path=str(spill_dir / _PREPARED_INPUT_SUBPROCESS_FAULT_DUMP_FILENAME),
        fault_dump_delay_sec=_prepared_input_fault_dump_delay_sec(resolved_timeout_sec),
    )
    parent_conn, child_conn = context.Pipe(duplex=False)
    process = context.Process(
        target=_prepare_ocr_inputs_worker_entry,
        args=(request, child_conn),
        daemon=False,
    )
    process.start()
    child_conn.close()
    try:
        envelope = _wait_for_prepared_input_worker_envelope(
            parent_conn,
            process,
            request=request,
            timeout_sec=resolved_timeout_sec,
            cancel_event=cancel_event,
        )
    finally:
        parent_conn.close()
    if envelope.payload is None:
        raise PreparedInputSubprocessError(
            "prepared-input subprocess reported success without a payload",
            input_sup=input_sup,
            stage=envelope.stage,
            pid=envelope.pid,
            timeout_sec=resolved_timeout_sec,
        )
    if verbose:
        logger.info(
            "prepared-input subprocess finished: rows=%d spill_dir=%s",
            len(envelope.payload),
            spill_dir,
        )
    return envelope.payload


def _dedupe_by_exact_image_identity(
    items: list[_T],
    *,
    image_getter: Callable[[_T], Image.Image],
    discriminator_getter: Callable[[_T], Any] | None = None,
) -> tuple[list[_T], list[int], list[int]]:
    key_to_unique_index: dict[Any, int] = {}
    unique_items: list[_T] = []
    item_to_unique_index: list[int] = []
    unique_group_sizes: list[int] = []

    for item in items:
        image = image_getter(item)
        key: Any = _exact_image_identity_key(image)
        if discriminator_getter is not None:
            key = (key, discriminator_getter(item))
        unique_index = key_to_unique_index.get(key)
        if unique_index is None:
            unique_index = len(unique_items)
            key_to_unique_index[key] = unique_index
            unique_items.append(item)
            unique_group_sizes.append(0)
        unique_group_sizes[unique_index] += 1
        item_to_unique_index.append(unique_index)

    return unique_items, item_to_unique_index, unique_group_sizes


def _resolve_paddle_runtime_overrides(
    *,
    role: str,
    overrides: PaddleOCRVLRuntimeOverrides,
) -> ResolvedLlamaRuntimeOverrides:
    normalized_role = LlamaServerRole(role)
    return ResolvedLlamaRuntimeOverrides(
        profile=overrides.profile,
        port=overrides.port if overrides.port is not None else DEFAULT_ROLE_PORTS[normalized_role],
        threads=overrides.threads,
        threads_batch=overrides.threads_batch,
        ctx_size=overrides.ctx_size if overrides.ctx_size is not None else LOCAL_PADDLE_CTX_SIZE,
        gpu_layers=overrides.gpu_layers,
        no_mmproj_offload=overrides.no_mmproj_offload,
        startup_timeout_sec=overrides.startup_timeout_sec,
    )


def _resolve_qwen_runtime_overrides(
    overrides: Qwen35RuntimeOverrides,
) -> ResolvedLlamaRuntimeOverrides:
    return ResolvedLlamaRuntimeOverrides(
        profile=overrides.profile,
        port=overrides.port if overrides.port is not None else DEFAULT_ROLE_PORTS[LlamaServerRole.CORRECTOR],
        threads=overrides.threads,
        threads_batch=overrides.threads_batch,
        gpu_layers=overrides.gpu_layers,
        no_mmproj_offload=overrides.no_mmproj_offload,
        startup_timeout_sec=overrides.startup_timeout_sec,
        ctx_size=overrides.ctx_size if overrides.ctx_size is not None else LOCAL_QWEN_CTX_SIZE,
        n_predict=overrides.n_predict if overrides.n_predict is not None else LOCAL_QWEN_MAX_NEW_TOKENS,
        reasoning=overrides.reasoning if overrides.reasoning is not None else "off",
    )


def _build_paddle_backend_config(
    *,
    base_config: OCRBackendConfig,
    role: str,
    overrides: PaddleOCRVLRuntimeOverrides,
) -> OCRBackendConfig:
    resolved = _resolve_paddle_runtime_overrides(role=role, overrides=overrides)
    return replace(
        base_config,
        role=role,
        profile=resolved.profile,
        port=resolved.port,
        threads=resolved.threads,
        threads_batch=resolved.threads_batch,
        ctx_size=resolved.ctx_size,
        gpu_layers=resolved.gpu_layers,
        no_mmproj_offload=resolved.no_mmproj_offload,
        startup_timeout_sec=resolved.startup_timeout_sec,
    )


def _build_fast_backend_config(
    *,
    base_config: OCRBackendConfig,
    role: str,
    paddle_runtime_overrides: PaddleOCRVLRuntimeOverrides,
) -> OCRBackendConfig:
    if base_config.engine is OCREngine.LLAMA_SERVER:
        return _build_paddle_backend_config(
            base_config=base_config,
            role=role,
            overrides=paddle_runtime_overrides,
        )
    if role == "ocr-fast":
        return replace(base_config, role=role, hf_min_pixels=HF_FAST_MIN_PIXELS)
    return replace(base_config, role=role)


def convert_sup_to_srt(
    input_sup: Path,
    output_srt: Path,
    hf_device: str = "auto",
    hf_dtype: str = "auto",
    engine: str | OCREngine = OCREngine.HF,
    ocr_mode: str = "default",
    detector_output: Path | None = None,
    detector_mode: str = "default",
    corrector_config: CorrectorConfig | None = None,
    model_id: str = DEFAULT_MODEL_ID,
    max_items: int | None = None,
    max_new_tokens: int = 256,
    local_files_only: bool = True,
    enable_furigana_mask: bool = False,
    detector_family_addon: bool = False,
    srt_policy: str = "safe",
    runtime_binary_path: Path | None = None,
    runtime_host: str = "127.0.0.1",
    paddle_runtime_overrides: PaddleOCRVLRuntimeOverrides | None = None,
    use_temp_ocr_image_files: bool | None = None,
    verbose: bool = True,
    progress_callback: Callable[[ConversionProgressEvent], None] | None = None,
    cancel_event: threading.Event | None = None,
    japanese_detector: bool = False,
    overwrite_paths: frozenset[Path] = frozenset(),
) -> ConversionResult:
    if not input_sup.exists():
        raise FileNotFoundError(f"Input SUP file not found: {input_sup}")

    _raise_if_conversion_cancelled(cancel_event, stage="startup")
    started_at = time.monotonic()
    logger.info("starting conversion: input=%s output=%s", input_sup, output_srt)
    _emit_conversion_progress(
        progress_callback,
        started_at=started_at,
        phase="prepare_started",
    )
    normalized_engine = normalize_ocr_engine(engine)
    normalized_ocr_mode = _normalize_ocr_mode(ocr_mode)
    normalized_detector_mode = _normalize_detector_mode(detector_mode)
    allow_hf_auto_cpu_fallback = normalized_engine is OCREngine.HF and hf_device == "auto"
    resolved_hf_device = resolve_hf_device(hf_device) if normalized_engine is OCREngine.HF else None
    resolved_paddle_runtime = paddle_runtime_overrides or PaddleOCRVLRuntimeOverrides()
    runtime_label = resolved_hf_device if resolved_hf_device is not None else resolved_paddle_runtime.profile
    if japanese_detector and detector_output is None and corrector_config is None:
        raise ValueError("Japanese detector requires detector output or correction")
    if detector_output is not None and normalized_engine is not OCREngine.LLAMA_SERVER:
        raise ValueError("detector output requires the llama-server engine")
    if detector_output is not None and normalized_ocr_mode != "default":
        raise ValueError("detector output requires the default OCR mode")
    if normalized_detector_mode != "default" and normalized_engine is not OCREngine.LLAMA_SERVER:
        raise ValueError("detector mode overrides require the llama-server engine")
    if normalized_detector_mode != "default" and normalized_ocr_mode != "default":
        raise ValueError("detector mode overrides require the default OCR mode")
    if corrector_config is not None and normalized_engine is not OCREngine.LLAMA_SERVER:
        raise ValueError("correction requires the llama-server engine")
    if corrector_config is not None and normalized_ocr_mode != "default":
        raise ValueError("correction requires the default OCR mode")
    backend_config = OCRBackendConfig(
        engine=normalized_engine,
        model_id=model_id,
        device=resolved_hf_device,
        hf_dtype=hf_dtype,
        max_new_tokens=max_new_tokens,
        local_files_only=local_files_only,
        role="ocr",
        binary_path=runtime_binary_path,
        host=runtime_host,
    )

    if verbose:
        logger.info("ocr mode: %s", normalized_ocr_mode)
        if detector_output is not None or corrector_config is not None:
            logger.info("detector mode: %s", normalized_detector_mode)
        logger.info("furigana masking: %s", "enabled" if enable_furigana_mask else "disabled")
        logger.info(
            "temp OCR image files: %s",
            "enabled" if _prepare_inputs_in_subprocess_enabled(use_temp_ocr_image_files) else "disabled",
        )
        logger.info("srt policy: %s", srt_policy)

    if normalized_ocr_mode == "fast":
        return _convert_sup_to_srt_fast(
            input_sup=input_sup,
            output_srt=output_srt,
            overwrite_paths=overwrite_paths,
            backend_config=backend_config,
            paddle_runtime_overrides=resolved_paddle_runtime,
            runtime_label=runtime_label,
            allow_hf_auto_cpu_fallback=allow_hf_auto_cpu_fallback,
            max_items=max_items,
            enable_furigana_mask=enable_furigana_mask,
            use_temp_ocr_image_files=use_temp_ocr_image_files,
            srt_policy=srt_policy,
            verbose=verbose,
            progress_callback=progress_callback,
            progress_started_at=started_at,
            cancel_event=cancel_event,
        )
    if detector_output is not None or corrector_config is not None:
        return _convert_sup_to_srt_default_with_detector(
            input_sup=input_sup,
            output_srt=output_srt,
            overwrite_paths=overwrite_paths,
            backend_config=backend_config,
            paddle_runtime_overrides=resolved_paddle_runtime,
            runtime_label=runtime_label,
            detector_output=detector_output,
            detector_mode=normalized_detector_mode,
            corrector_config=corrector_config,
            japanese_detector=japanese_detector,
            detector_family_addon=detector_family_addon,
            max_items=max_items,
            enable_furigana_mask=enable_furigana_mask,
            use_temp_ocr_image_files=use_temp_ocr_image_files,
            srt_policy=srt_policy,
            verbose=verbose,
            progress_callback=progress_callback,
            progress_started_at=started_at,
            cancel_event=cancel_event,
        )

    _raise_if_conversion_cancelled(cancel_event, stage="prepared-input collection")
    with _managed_prepared_ocr_inputs(
        input_sup,
        max_items=max_items,
        enable_furigana_mask=enable_furigana_mask,
        use_temp_ocr_image_files=use_temp_ocr_image_files,
        verbose=verbose,
        cancel_event=cancel_event,
    ) as prepared_inputs:
        _emit_conversion_progress(
            progress_callback,
            started_at=started_at,
            phase="prepare_completed",
            total_rows=len(prepared_inputs),
        )
        _emit_conversion_progress(
            progress_callback,
            started_at=started_at,
            phase="backend_loading",
            branch_label="default",
            role="ocr",
            total_rows=len(prepared_inputs),
            branch_total_rows=len(prepared_inputs),
        )
        with _managed_ocr_backend(
            _build_paddle_backend_config(
                base_config=backend_config,
                role="ocr",
                overrides=resolved_paddle_runtime,
            ) if normalized_engine is OCREngine.LLAMA_SERVER else backend_config,
            allow_hf_auto_cpu_fallback=allow_hf_auto_cpu_fallback,
            verbose=verbose,
        ) as (active_backend, runtime_used):
            if verbose:
                _log_runtime_selection(engine=normalized_engine, runtime_used=runtime_used)
            _emit_conversion_progress(
                progress_callback,
                started_at=started_at,
                phase="backend_ready",
                branch_label="default",
                role="ocr",
                total_rows=len(prepared_inputs),
                branch_total_rows=len(prepared_inputs),
            )
            texts = _recognize_prepared_inputs(
                prepared_inputs,
                backend=active_backend,
                verbose=verbose,
                branch_label="default",
                progress_callback=progress_callback,
                progress_started_at=started_at,
                cancel_event=cancel_event,
            )
        if normalized_engine is OCREngine.HF:
            backend_config = replace(backend_config, device=runtime_used)
        _read_paddle_16(
            _ruby_inputs(prepared_inputs, texts), texts,
            backend_config=backend_config, overrides=resolved_paddle_runtime,
            verbose=verbose, cancel_event=cancel_event,
        )
        _raise_if_conversion_cancelled(cancel_event, stage="result assembly")
        segments = [
            segment
            for item, text in zip(prepared_inputs, texts, strict=True)
            if (segment := _build_window_text_segment(item, text)) is not None
        ]
        return _finish_conversion(
            entries=_build_subtitle_entries(segments, srt_policy=srt_policy),
            output_srt=output_srt,
            overwrite_paths=overwrite_paths,
            processed_count=len(prepared_inputs),
            device_used=runtime_used,
            ruby_unresolved_count=sum(bool(_RUBY_TAG.search(text)) for text in texts),
            progress_callback=progress_callback,
            started_at=started_at,
            cancel_event=cancel_event,
            verbose=verbose,
        )


def _convert_sup_to_srt_fast(
    *,
    input_sup: Path,
    output_srt: Path,
    overwrite_paths: frozenset[Path],
    backend_config: OCRBackendConfig,
    paddle_runtime_overrides: PaddleOCRVLRuntimeOverrides,
    runtime_label: str,
    allow_hf_auto_cpu_fallback: bool,
    max_items: int | None,
    enable_furigana_mask: bool,
    use_temp_ocr_image_files: bool | None,
    srt_policy: str,
    verbose: bool,
    progress_callback: Callable[[ConversionProgressEvent], None] | None,
    progress_started_at: float,
    cancel_event: threading.Event | None,
) -> ConversionResult:
    _raise_if_conversion_cancelled(cancel_event, stage="prepared-input collection")
    with _managed_prepared_ocr_inputs(
        input_sup,
        max_items=max_items,
        enable_furigana_mask=enable_furigana_mask,
        use_temp_ocr_image_files=use_temp_ocr_image_files,
        verbose=verbose,
        cancel_event=cancel_event,
    ) as prepared_inputs:
        _emit_conversion_progress(
            progress_callback,
            started_at=progress_started_at,
            phase="prepare_completed",
            total_rows=len(prepared_inputs),
        )
        wide_inputs = [item for item in prepared_inputs if not _prepared_is_tall(item)]
        tall_inputs = [item for item in prepared_inputs if _prepared_is_tall(item)]
        wide_plan = _build_prepared_recognition_plan(wide_inputs)
        tall_plan = _build_prepared_recognition_plan(tall_inputs)
        _emit_conversion_progress(
            progress_callback,
            started_at=progress_started_at,
            phase="partition_completed",
            total_rows=len(prepared_inputs),
            wide_total_rows=len(wide_inputs),
            tall_total_rows=len(tall_inputs),
            wide_total_unique=wide_plan.total_unique,
            tall_total_unique=tall_plan.total_unique,
        )

        if verbose:
            logger.info(
                "hybrid OCR partitioned rows: non_tall=%d tall=%d threshold=%.1f",
                len(wide_inputs),
                len(tall_inputs),
                TALL_SUBTITLE_RATIO_THRESHOLD,
            )

        backend_specs: list[tuple[str, OCRBackendConfig]] = []
        if wide_inputs:
            backend_specs.append(
                (
                    "ocr-fast",
                    _build_fast_backend_config(
                        base_config=backend_config,
                        role="ocr-fast",
                        paddle_runtime_overrides=paddle_runtime_overrides,
                    ),
                )
            )
        if tall_inputs:
            backend_specs.append(
                (
                    "ocr",
                    _build_fast_backend_config(
                        base_config=backend_config,
                        role="ocr",
                        paddle_runtime_overrides=paddle_runtime_overrides,
                    ),
                )
            )

        device_logged = False
        active_runtime_label = runtime_label
        active_hf_device = backend_config.device
        recognized_by_index: dict[int, str] = {}

        for role, config in backend_specs:
            _raise_if_conversion_cancelled(cancel_event, stage=f"{role} backend setup")
            branch_inputs = wide_inputs if role == "ocr-fast" else tall_inputs
            branch_plan = wide_plan if role == "ocr-fast" else tall_plan
            branch_label = "non-tall-fast" if role == "ocr-fast" else "tall-default"
            if not branch_inputs:
                continue
            active_config = (
                replace(config, device=active_hf_device)
                if backend_config.engine is OCREngine.HF
                else config
            )
            _emit_conversion_progress(
                progress_callback,
                started_at=progress_started_at,
                phase="backend_loading",
                branch_label=branch_label,
                role=role,
                total_rows=len(prepared_inputs),
                wide_total_rows=len(wide_inputs),
                tall_total_rows=len(tall_inputs),
                branch_total_rows=len(branch_inputs),
                wide_total_unique=wide_plan.total_unique,
                tall_total_unique=tall_plan.total_unique,
                branch_total_unique=branch_plan.total_unique,
            )
            with _managed_ocr_backend(
                active_config,
                allow_hf_auto_cpu_fallback=allow_hf_auto_cpu_fallback,
                verbose=verbose,
            ) as (backend, runtime_used):
                if backend_config.engine is OCREngine.HF:
                    active_hf_device = runtime_used
                    active_runtime_label = runtime_used
                if verbose and not device_logged:
                    _log_runtime_selection(engine=backend_config.engine, runtime_used=runtime_used)
                device_logged = True
                _emit_conversion_progress(
                    progress_callback,
                    started_at=progress_started_at,
                    phase="backend_ready",
                    branch_label=branch_label,
                    role=role,
                    total_rows=len(prepared_inputs),
                    wide_total_rows=len(wide_inputs),
                    tall_total_rows=len(tall_inputs),
                    branch_total_rows=len(branch_inputs),
                    wide_total_unique=wide_plan.total_unique,
                    tall_total_unique=tall_plan.total_unique,
                    branch_total_unique=branch_plan.total_unique,
                )
                if role == "ocr-fast":
                    if verbose:
                        logger.info("running fast OCR branch: non_tall=%d role=ocr-fast", len(branch_inputs))
                elif verbose:
                    logger.info("running default OCR branch: tall=%d role=ocr", len(branch_inputs))
                branch_texts = _recognize_prepared_inputs(
                    branch_inputs,
                    backend=backend,
                    verbose=verbose,
                    branch_label=branch_label,
                    recognition_plan=branch_plan,
                    progress_callback=progress_callback,
                    progress_started_at=progress_started_at,
                    cancel_event=cancel_event,
                )
                for item, text in zip(branch_inputs, branch_texts, strict=True):
                    recognized_by_index[item.index] = text

        texts = [recognized_by_index[item.index] for item in prepared_inputs]
        _read_paddle_16(
            _ruby_inputs(prepared_inputs, texts), texts,
            backend_config=replace(backend_config, device=active_hf_device),
            overrides=paddle_runtime_overrides, verbose=verbose, cancel_event=cancel_event,
        )
        _raise_if_conversion_cancelled(cancel_event, stage="result assembly")
        segments = [
            segment
            for item, text in zip(prepared_inputs, texts, strict=True)
            if (segment := _build_window_text_segment(item, text)) is not None
        ]
        return _finish_conversion(
            entries=_build_subtitle_entries(segments, srt_policy=srt_policy),
            output_srt=output_srt,
            overwrite_paths=overwrite_paths,
            processed_count=len(prepared_inputs),
            device_used=active_runtime_label,
            ruby_unresolved_count=sum(bool(_RUBY_TAG.search(text)) for text in texts),
            progress_callback=progress_callback,
            started_at=progress_started_at,
            cancel_event=cancel_event,
            verbose=verbose,
            wide_total_rows=len(wide_inputs),
            tall_total_rows=len(tall_inputs),
            wide_total_unique=wide_plan.total_unique,
            tall_total_unique=tall_plan.total_unique,
        )


def _convert_sup_to_srt_default_with_detector(
    *,
    input_sup: Path,
    output_srt: Path,
    overwrite_paths: frozenset[Path],
    backend_config: OCRBackendConfig,
    paddle_runtime_overrides: PaddleOCRVLRuntimeOverrides,
    runtime_label: str,
    detector_output: Path | None,
    detector_mode: str,
    corrector_config: CorrectorConfig | None,
    japanese_detector: bool,
    detector_family_addon: bool,
    max_items: int | None,
    enable_furigana_mask: bool,
    use_temp_ocr_image_files: bool | None,
    srt_policy: str,
    verbose: bool,
    progress_callback: Callable[[ConversionProgressEvent], None] | None,
    progress_started_at: float,
    cancel_event: threading.Event | None,
) -> ConversionResult:
    _raise_if_conversion_cancelled(cancel_event, stage="prepared-input collection")
    with _managed_prepared_ocr_inputs(
        input_sup,
        max_items=max_items,
        enable_furigana_mask=enable_furigana_mask,
        use_temp_ocr_image_files=use_temp_ocr_image_files,
        verbose=verbose,
        cancel_event=cancel_event,
    ) as prepared_inputs:
        def report(phase: str, *, output_rows: int | None = None) -> None:
            _emit_conversion_progress(
                progress_callback,
                started_at=progress_started_at,
                phase=phase,
                total_rows=len(prepared_inputs),
                branch_label="default" if phase.startswith("backend") else None,
                output_rows=output_rows,
            )

        report("prepare_completed")
        report("backend_loading")
        with _managed_ocr_backend(
            _build_paddle_backend_config(
                base_config=backend_config,
                role="ocr",
                overrides=paddle_runtime_overrides,
            ),
            allow_hf_auto_cpu_fallback=False,
            verbose=verbose,
        ) as (baseline_backend, _):
            report("backend_ready")
            if verbose:
                _log_runtime_selection(engine=backend_config.engine, runtime_used=runtime_label)
            baseline_texts = _recognize_prepared_inputs(
                prepared_inputs,
                backend=baseline_backend,
                verbose=verbose,
                branch_label="default",
                progress_callback=progress_callback,
                progress_started_at=progress_started_at,
                cancel_event=cancel_event,
            )

        _raise_if_conversion_cancelled(cancel_event, stage="detector preparation")
        report("detecting")
        # Ruby rows are resolved in the shared 1.6 pass. Never send them to
        # the wider 1.8 repeat or the family add-on for a second correction.
        ruby_inputs = _ruby_inputs(prepared_inputs, baseline_texts)
        ruby_indices = {item.index for item in ruby_inputs}
        review_inputs = [item for item in prepared_inputs if item.index not in ruby_indices]
        review_texts = [baseline_texts[item.index] for item in review_inputs]
        detector_records = _build_detector_surface_records(
            prepared_inputs=review_inputs,
            baseline_texts=review_texts,
            ruby_inputs=ruby_inputs,
            output_texts=baseline_texts,
            detector_backend_config=backend_config,
            paddle_runtime_overrides=paddle_runtime_overrides,
            detector_mode=detector_mode,
            japanese_detector=japanese_detector,
            verbose=verbose,
            cancel_event=cancel_event,
        )
        if detector_family_addon:
            dominant_family, addon_records = _build_dominant_family_addon_records(
                prepared_inputs=review_inputs,
                baseline_texts=review_texts,
                s1_detector_records=detector_records,
            )
            detector_records.extend(addon_records)
            if verbose:
                if dominant_family is None:
                    logger.info("dominant-family detector add-on: no repeated single-char kanji family found")
                else:
                    logger.info(
                        "dominant-family detector add-on: family=%s added_rows=%d",
                        dominant_family,
                        len(addon_records),
                    )
        _raise_if_conversion_cancelled(cancel_event, stage="detection")

        correction_records: list[ConservativeCorrectionRecord] = []
        final_texts = list(baseline_texts)
        if corrector_config is not None:
            _raise_if_conversion_cancelled(cancel_event, stage="correction")
            report("correcting")
            correction_records = _apply_conservative_corrections(
                prepared_inputs=prepared_inputs,
                detector_records=detector_records,
                corrector_config=corrector_config,
                runtime_binary_path=backend_config.binary_path,
                runtime_host=backend_config.host,
                verbose=verbose,
                cancel_event=cancel_event,
            )
            _raise_if_conversion_cancelled(cancel_event, stage="correction")
            for record in correction_records:
                final_texts[record.index] = record.conservative_merged_text

        segments = [
            segment
            for item, text in zip(prepared_inputs, final_texts, strict=True)
            if (segment := _build_window_text_segment(item, text)) is not None
        ]
        return _finish_conversion(
            entries=_build_subtitle_entries(segments, srt_policy=srt_policy),
            output_srt=output_srt,
            overwrite_paths=overwrite_paths,
            processed_count=len(prepared_inputs),
            device_used=runtime_label,
            ruby_unresolved_count=sum(bool(_RUBY_TAG.search(text)) for text in final_texts),
            progress_callback=progress_callback,
            started_at=progress_started_at,
            cancel_event=cancel_event,
            verbose=verbose,
            detector_output=detector_output,
            detector_records=detector_records,
            corrector_output=corrector_config.output_path if corrector_config else None,
            correction_records=correction_records,
        )


@dataclass(frozen=True)
class PendingSrt:
    entries: list[SubtitleEntry]
    result: ConversionResult


class SrtSaveError(OSError):
    """Keep completed cues available for a save retry without running OCR again."""

    def __init__(self, cause: OSError, pending: PendingSrt) -> None:
        super().__init__(str(cause))
        self.pending = pending


def _finish_conversion(
    *,
    entries: list[SubtitleEntry],
    output_srt: Path,
    overwrite_paths: frozenset[Path],
    processed_count: int,
    device_used: str,
    ruby_unresolved_count: int,
    progress_callback: Callable[[ConversionProgressEvent], None] | None,
    started_at: float,
    cancel_event: threading.Event | None,
    verbose: bool,
    wide_total_rows: int | None = None,
    tall_total_rows: int | None = None,
    wide_total_unique: int | None = None,
    tall_total_unique: int | None = None,
    detector_output: Path | None = None,
    detector_records: list[HybridDetectorRecord] | None = None,
    corrector_output: Path | None = None,
    correction_records: list[ConservativeCorrectionRecord] | None = None,
) -> ConversionResult:
    _raise_if_conversion_cancelled(cancel_event, stage="output write")
    if not entries:
        raise ValueError(
            "OCR produced no usable subtitles. No output was saved. Check the SUP file or try another OCR mode."
        )

    def report(phase: str) -> None:
        _emit_conversion_progress(
            progress_callback,
            started_at=started_at,
            phase=phase,
            total_rows=processed_count,
            output_rows=len(entries),
            wide_total_rows=wide_total_rows,
            tall_total_rows=tall_total_rows,
            wide_total_unique=wide_total_unique,
            tall_total_unique=tall_total_unique,
        )

    detector_records = detector_records or []
    correction_records = correction_records or []
    fallback_count = sum(record.corrector_status == "fallback_baseline" for record in correction_records)
    result = ConversionResult(
        output_srt=output_srt,
        processed_count=processed_count,
        written_count=len(entries),
        device_used=device_used,
        detector_record_count=len(detector_records),
        correction_record_count=len(correction_records),
        correction_applied_count=sum(1 for record in correction_records if record.merged_changed),
        correction_fallback_count=fallback_count,
        ruby_unresolved_count=ruby_unresolved_count,
    )
    try:
        report("write_started")
        _raise_if_conversion_cancelled(cancel_event, stage="output write")
        # Stage all files first. The stack publishes the SRT last, only if
        # every write, flush and manifest publication has succeeded.
        with ExitStack() as batch:
            write_srt(entries, output_srt, overwrite=output_srt in overwrite_paths, batch=batch)
            if detector_output is not None:
                write_hybrid_detector_records(
                    detector_output, detector_records,
                    overwrite=detector_output in overwrite_paths, batch=batch,
                )
            if corrector_output is not None:
                write_correction_records(
                    corrector_output, correction_records,
                    overwrite=corrector_output in overwrite_paths, batch=batch,
                )
            _raise_if_conversion_cancelled(cancel_event, stage="output write")
            # Catch conflicts across the whole set before publishing any file.
            # Each writer also checks atomically at publication time.
            for path in (output_srt, detector_output, corrector_output):
                if path is not None and path not in overwrite_paths and (path.exists() or path.is_symlink()):
                    raise FileExistsError(f"Output already exists. Choose a different file name: {path}")
    except OSError as exc:
        raise SrtSaveError(exc, PendingSrt(entries, result)) from exc

    report("finished")
    if verbose:
        logger.info(
            "conversion finished: processed=%d written=%d detector_disagreements=%d correction_rows=%d correction_fallbacks=%d output=%s",
            processed_count, len(entries), len(detector_records), len(correction_records), fallback_count, output_srt,
        )
    return result


def _normalize_ocr_mode(ocr_mode: str) -> str:
    normalized = ocr_mode.strip().lower()
    if normalized in {"default", "fast"}:
        return normalized
    raise ValueError(f"unsupported OCR mode: {ocr_mode!r}")


def _normalize_detector_mode(detector_mode: str) -> str:
    normalized = detector_mode.strip().lower()
    if normalized in {"default", "wider"}:
        return normalized
    raise ValueError(f"unsupported detector mode: {detector_mode!r}")


@contextmanager
def _managed_prepared_ocr_inputs(
    input_sup: Path,
    *,
    max_items: int | None,
    enable_furigana_mask: bool,
    use_temp_ocr_image_files: bool | None,
    verbose: bool,
    cancel_event: threading.Event | None = None,
) -> Iterator[list[_PreparedOCRInput]]:
    _raise_if_conversion_cancelled(cancel_event, stage="prepared-input collection")

    def require_frames(prepared: list[_PreparedOCRInput]) -> list[_PreparedOCRInput]:
        _raise_if_conversion_cancelled(cancel_event, stage="prepared-input collection")
        if not prepared:
            raise ValueError("No readable subtitles found. Check that the SUP file is complete and contains subtitles.")
        return prepared

    if not _prepare_inputs_in_subprocess_enabled(use_temp_ocr_image_files):
        prepared = _collect_prepared_ocr_inputs_inprocess(
            input_sup,
            max_items=max_items,
            enable_furigana_mask=enable_furigana_mask,
            verbose=verbose,
            cancel_event=cancel_event,
        )
        yield require_frames(prepared)
        return

    with TemporaryDirectory(prefix="istots-prepared-inputs-") as temp_dir:
        spill_dir = Path(temp_dir)
        if verbose:
            logger.info("collecting prepared OCR inputs in subprocess: spill_dir=%s", spill_dir)
        prepared = _collect_prepared_ocr_inputs_via_subprocess(
            input_sup,
            max_items=max_items,
            enable_furigana_mask=enable_furigana_mask,
            verbose=verbose,
            spill_dir=spill_dir,
            cancel_event=cancel_event,
        )
        yield require_frames(prepared)


def _collect_prepared_ocr_inputs(
    input_sup: Path,
    *,
    max_items: int | None,
    enable_furigana_mask: bool,
    verbose: bool,
) -> list[_PreparedOCRInput]:
    return _collect_prepared_ocr_inputs_inprocess(
        input_sup,
        max_items=max_items,
        enable_furigana_mask=enable_furigana_mask,
        verbose=verbose,
    )


def _collect_prepared_ocr_inputs_inprocess(
    input_sup: Path,
    *,
    max_items: int | None,
    enable_furigana_mask: bool,
    verbose: bool,
    cancel_event: threading.Event | None = None,
) -> list[_PreparedOCRInput]:
    total = 0

    def on_total(count: int) -> None:
        nonlocal total
        total = count
        if verbose:
            logger.info("parsed SUP OCR inputs: total=%d", total)

    try:
        frames = list(
            iter_sup_window_frames(
                input_sup,
                max_items=max_items,
                on_total=on_total,
                cancel_callback=(
                    None
                    if cancel_event is None
                    else lambda: _raise_if_conversion_cancelled(cancel_event, stage="prepared-input collection")
                ),
            )
        )
    finally:
        release_parser_predecode_workers()
    _raise_if_conversion_cancelled(cancel_event, stage="furigana masking")
    if enable_furigana_mask:
        if verbose:
            logger.info("building furigana mask statistics by orientation")
        images = [
            result.image
            for result in build_furigana_masks(
                [frame.image for frame in frames],
                cancel_callback=(
                    None
                    if cancel_event is None
                    else lambda: _raise_if_conversion_cancelled(cancel_event, stage="furigana masking")
                ),
            )
        ]
    else:
        images = [frame.image for frame in frames]
    return [
        _PreparedOCRInput(
            index=index,
            raw_index=frame.raw_index,
            window_id=frame.window_id,
            left=frame.left,
            top=frame.top,
            right=frame.right,
            bottom=frame.bottom,
            start=frame.start,
            end=frame.end,
            image_width=image.width,
            image_height=image.height,
            image_mode=image.mode,
            image=image,
        )
        for index, (frame, image) in enumerate(zip(frames, images, strict=True))
    ]


def _open_ocr_backend(
    config: OCRBackendConfig,
    *,
    allow_hf_auto_cpu_fallback: bool,
    verbose: bool,
) -> tuple[Any, str]:
    if config is None:
        raise RuntimeError("OCR backend config is required")

    runtime_used = config.device or config.profile
    try:
        return _attempt_open_ocr_backend(config, verbose=verbose), runtime_used
    except Exception as exc:
        if allow_hf_auto_cpu_fallback and config.engine is OCREngine.HF and config.device == "gpu":
            if verbose:
                logger.warning("GPU init failed (%s). Retrying with CPU.", exc)
            cpu_config = replace(config, device="cpu")
            return _attempt_open_ocr_backend(cpu_config, verbose=verbose), "cpu"
        raise


def _attempt_open_ocr_backend(
    config: OCRBackendConfig,
    *,
    verbose: bool,
) -> Any:
    if verbose:
        logger.info(
            "loading OCR backend: engine=%s role=%s model=%s runtime=%s",
            config.engine,
            config.role,
            config.model_id,
            config.device or config.profile,
        )
    return create_ocr_backend(config)


def _close_ocr_backend(backend: Any | None, *, verbose: bool) -> None:
    if backend is None:
        return
    if hasattr(backend, "close"):
        try:
            backend.close()
            if verbose:
                logger.info("OCR backend released from device memory")
        except Exception as exc:
            logger.warning("failed to release OCR backend cleanly: %s", exc)


@contextmanager
def _managed_ocr_backend(
    config: OCRBackendConfig,
    *,
    allow_hf_auto_cpu_fallback: bool,
    verbose: bool,
) -> Iterator[tuple[Any, str]]:
    backend = None
    runtime_used = config.device or config.profile
    try:
        backend, runtime_used = _open_ocr_backend(
            config,
            allow_hf_auto_cpu_fallback=allow_hf_auto_cpu_fallback,
            verbose=verbose,
        )
        yield backend, runtime_used
    finally:
        _close_ocr_backend(backend, verbose=verbose)


def _recognize_prepared_inputs(
    prepared_inputs: list[_PreparedOCRInput],
    *,
    backend: Any,
    verbose: bool,
    branch_label: str,
    recognition_plan: _PreparedOCRRecognitionPlan | None = None,
    progress_callback: Callable[[ConversionProgressEvent], None] | None = None,
    progress_started_at: float | None = None,
    cancel_event: threading.Event | None = None,
) -> list[str]:
    if not prepared_inputs:
        return []

    _raise_if_conversion_cancelled(cancel_event, stage=f"{branch_label} OCR setup")
    plan = recognition_plan or _build_prepared_recognition_plan(prepared_inputs)

    recognized_unique: list[str] = []
    total = plan.total_unique
    total_rows = plan.total_rows
    processed_rows = 0
    if progress_started_at is not None:
        _emit_conversion_progress(
            progress_callback,
            started_at=progress_started_at,
            phase="ocr_started",
            branch_label=branch_label,
            branch_total_rows=total_rows,
            branch_total_unique=total,
        )
    for processed, item in enumerate(plan.unique_inputs, start=1):
        _raise_if_conversion_cancelled(cancel_event, stage=f"{branch_label} OCR")
        unique_index = processed - 1
        if verbose:
            logger.info(
                "OCR started: branch=%s %s rows=%d",
                branch_label,
                _progress_label(processed, total),
                plan.unique_group_sizes[unique_index],
            )
        ocr_started = time.monotonic()
        image = _prepared_image(item)
        with _cancellable_request(cancel_event, stage=f"{branch_label} OCR"):
            text = _recognize_single_image(backend, image)
        recognized_unique.append(text)
        processed_rows += plan.unique_group_sizes[unique_index]
        if progress_started_at is not None:
            _emit_conversion_progress(
                progress_callback,
                started_at=progress_started_at,
                phase="ocr_progress",
                branch_label=branch_label,
                branch_total_rows=total_rows,
                branch_processed_rows=processed_rows,
                branch_total_unique=total,
                branch_processed_unique=processed,
            )
        if verbose:
            state = "accepted" if text else "skipped (empty)"
            logger.info(
                "OCR finished: branch=%s %s %s rows=%d elapsed=%.2fs",
                branch_label,
                _progress_label(processed, total),
                state,
                plan.unique_group_sizes[unique_index],
                time.monotonic() - ocr_started,
            )

    return [recognized_unique[unique_index] for unique_index in plan.item_to_unique_index]


def _recognize_single_image(backend: Any, image: Image.Image) -> str:
    if hasattr(backend, "recognize"):
        return backend.recognize(image)
    if hasattr(backend, "recognize_batch"):
        texts = backend.recognize_batch([image])
        if len(texts) != 1:
            raise RuntimeError(
                "OCR backend returned mismatched result count for single-image recognition: "
                f"expected=1 actual={len(texts)}"
            )
        return texts[0]
    raise RuntimeError("OCR backend does not provide recognize() or recognize_batch().")


def _ruby_inputs(
    prepared_inputs: list[_PreparedOCRInput],
    texts: list[str],
) -> list[_PreparedOCRInput]:
    return [item for item, text in zip(prepared_inputs, texts, strict=True) if _RUBY_TAG.search(text)]


def _read_paddle_16(
    ruby_inputs: list[_PreparedOCRInput],
    output_texts: list[str],
    *,
    comparisons: list[_PreparedOCRInput] | None = None,
    backend_config: OCRBackendConfig,
    overrides: PaddleOCRVLRuntimeOverrides,
    verbose: bool,
    cancel_event: threading.Event | None,
) -> list[str]:
    """Replace tagged rows in place and return only the detector's comparison reads."""
    pending = ruby_inputs + comparisons if comparisons else ruby_inputs
    if not pending:
        return []
    if ruby_inputs and verbose:
        logger.info("Paddle 1.6 ruby fallback: %d rows", len(ruby_inputs))
    _raise_if_conversion_cancelled(cancel_event, stage="Paddle 1.6 confirmation")
    if backend_config.engine is OCREngine.HF:
        # Older installations and local --model-id paths may have only the
        # primary model. An optional second read must not discard primary OCR.
        ruby_model = os.getenv("ISTOTS_HF_RUBY_MODEL_ID", "").strip() or RUBY_HF_MODEL_ID
        try:
            model_path = ensure_local_model(ruby_model)
        except (OSError, RuntimeError, ValueError) as exc:
            logger.warning(
                "Paddle 1.6 is unavailable. Keeping the primary OCR for %d tagged rows. "
                "Run 'istots setup --with-hf-fallback' or set ISTOTS_HF_RUBY_MODEL_ID. %s",
                len(ruby_inputs), exc,
            )
            return []
        if backend_config.model_id in (RUBY_HF_MODEL_ID, str(model_path)):
            return []
        config = replace(
            backend_config, model_id=str(model_path), role="ocr-compare",
        )
    else:
        config = _build_paddle_backend_config(
            base_config=replace(backend_config, model_id=DETECTOR_GGUF_MODEL_ID),
            role="ocr-compare",
            overrides=overrides,
        )
    try:
        with _managed_ocr_backend(config, allow_hf_auto_cpu_fallback=False, verbose=verbose) as (backend, _):
            reads = _recognize_prepared_inputs(
                pending, backend=backend, verbose=verbose,
                branch_label="detector-cross-version" if comparisons else "ruby-fallback",
                cancel_event=cancel_event,
            )
    except ConversionCancelledError:
        raise
    except (RuntimeError, OSError, ValueError) as exc:
        _raise_if_conversion_cancelled(cancel_event, stage="Paddle 1.6 confirmation")
        if comparisons:
            raise
        logger.warning(
            "Paddle 1.6 retry failed. Keeping the primary OCR for %d tagged rows. %s", len(ruby_inputs), exc,
        )
        return []
    ruby_count = len(ruby_inputs)
    for item, text in zip(ruby_inputs, reads[:ruby_count], strict=True):
        if text.strip() and not _RUBY_TAG.search(text):
            output_texts[item.index] = text
        else:
            logger.warning("Paddle 1.6 returned empty or tagged text for row %d, keeping 1.8", item.index)
    return reads[ruby_count:]


def _build_hybrid_detector_records(
    prepared_inputs: list[_PreparedOCRInput],
    baseline_texts: list[str],
    *,
    ruby_inputs: list[_PreparedOCRInput],
    output_texts: list[str],
    detector_backend_config: OCRBackendConfig,
    paddle_runtime_overrides: PaddleOCRVLRuntimeOverrides,
    japanese_detector: bool,
    verbose: bool,
    cancel_event: threading.Event | None = None,
) -> list[HybridDetectorRecord]:
    records = []
    pending, pending_baselines = prepared_inputs, baseline_texts
    if japanese_detector and prepared_inputs:
        records, pending, pending_baselines = _screen_with_japanese_detector(
            prepared_inputs, baseline_texts, paddle_runtime_overrides.profile, verbose, cancel_event
        )
    options = _read_paddle_16(
        ruby_inputs, output_texts, comparisons=pending, backend_config=detector_backend_config,
        overrides=paddle_runtime_overrides, verbose=verbose, cancel_event=cancel_event,
    )
    for item, baseline, option in zip(pending, pending_baselines, options, strict=True):
        if detector_comparison_key(baseline) != detector_comparison_key(option):
            records.append(_detector_disagreement(item, baseline, option, kana_size=False))
    return sorted(records, key=lambda record: record.index)


def _screen_with_japanese_detector(
    prepared_inputs: list[_PreparedOCRInput],
    baseline_texts: list[str],
    profile: str,
    verbose: bool,
    cancel_event: threading.Event | None,
) -> tuple[list[HybridDetectorRecord], list[_PreparedOCRInput], list[str]]:
    _raise_if_conversion_cancelled(cancel_event, stage="CPT-flex detector setup")
    with cpt_flex_backend(profile=profile) as backend:
        cpt_texts = _recognize_prepared_inputs(
            prepared_inputs, backend=backend, verbose=verbose, branch_label="detector-cpt-flex",
            cancel_event=cancel_event,
        )

    records = []
    pending = []
    pending_baselines = []
    for item, baseline, cpt in zip(prepared_inputs, baseline_texts, cpt_texts, strict=True):
        primary_key = detector_comparison_key(baseline)
        cpt_key = detector_comparison_key(cpt)
        if primary_key == cpt_key:
            continue
        if primary_key.translate(_KANA_SIZE) == cpt_key.translate(_KANA_SIZE):
            records.append(_detector_disagreement(item, baseline, cpt, kana_size=True))
        else:
            pending.append(item)
            pending_baselines.append(baseline)

    if verbose:
        logger.info(
            "CPT-flex detector: agreement=%d kana_size=%d paddle_confirmation=%d",
            len(prepared_inputs) - len(records) - len(pending), len(records), len(pending),
        )
    return records, pending, pending_baselines


_KANA_SIZE = str.maketrans(
    "ぁぃぅぇぉっゃゅょゎゕゖァィゥェォッャュョヮヵヶ",
    "あいうえおつやゆよわかけアイウエオツヤユヨワカケ",
)


def _detector_disagreement(
    item: _PreparedOCRInput, baseline: str, option: str, *, kana_size: bool,
) -> HybridDetectorRecord:
    diff = assess_difference(baseline, option, profile=DEFAULT_TEXT_DIFF_PROFILE)
    return HybridDetectorRecord(
        index=item.index,
        raw_index=item.raw_index,
        window_id=item.window_id,
        start_ms=_timedelta_to_ms(item.start),
        end_ms=_timedelta_to_ms(item.end),
        detector_branch="cpt_kana_size" if kana_size else "cross_version_default",
        shape="tall" if _prepared_is_tall(item) else "wide",
        ratio=_prepared_aspect_ratio(item),
        option_role="ocr-compare",
        baseline_text=baseline,
        option_text=option,
        diff_label=diff.label,
        meaningful=diff.meaningful,
        char_error_rate=diff.char_error_rate,
        source_tags=("cpt_kana_size" if kana_size else "hybrid_detector",),
        alternate_source_kind="cpt_flex" if kana_size else "default_1.6",
    )


def _build_detector_surface_records(
    *,
    prepared_inputs: list[_PreparedOCRInput],
    baseline_texts: list[str],
    ruby_inputs: list[_PreparedOCRInput],
    output_texts: list[str],
    detector_backend_config: OCRBackendConfig,
    paddle_runtime_overrides: PaddleOCRVLRuntimeOverrides,
    detector_mode: str,
    japanese_detector: bool,
    verbose: bool,
    cancel_event: threading.Event | None = None,
) -> list[HybridDetectorRecord]:
    detector_records = _build_hybrid_detector_records(
        prepared_inputs,
        baseline_texts,
        ruby_inputs=ruby_inputs,
        output_texts=output_texts,
        japanese_detector=japanese_detector,
        detector_backend_config=detector_backend_config,
        paddle_runtime_overrides=paddle_runtime_overrides,
        verbose=verbose,
        cancel_event=cancel_event,
    )
    if detector_mode != "wider":
        return detector_records

    p2_records = _build_p2_meaningful_temp0_records(
        prepared_inputs=prepared_inputs,
        baseline_texts=baseline_texts,
        detector_backend_config=detector_backend_config,
        paddle_runtime_overrides=paddle_runtime_overrides,
        verbose=verbose,
        cancel_event=cancel_event,
    )
    merged_records = _merge_detector_surface_records(
        primary_records=detector_records,
        extra_records=p2_records,
    )
    if verbose:
        overlap_count = len(detector_records) + len(p2_records) - len(merged_records)
        logger.info(
            "wider detector surface: s1_rows=%d p2_rows=%d overlap_rows=%d total_rows=%d",
            len(detector_records),
            len(p2_records),
            overlap_count,
            len(merged_records),
        )
    return merged_records


def _build_p2_meaningful_temp0_records(
    *,
    prepared_inputs: list[_PreparedOCRInput],
    baseline_texts: list[str],
    detector_backend_config: OCRBackendConfig,
    paddle_runtime_overrides: PaddleOCRVLRuntimeOverrides,
    verbose: bool,
    cancel_event: threading.Event | None = None,
) -> list[HybridDetectorRecord]:
    if not prepared_inputs:
        return []

    _raise_if_conversion_cancelled(cancel_event, stage="wider detection")
    baseline_by_index = dict(zip((item.index for item in prepared_inputs), baseline_texts, strict=True))
    detector_records: list[HybridDetectorRecord] = []
    config = _build_paddle_backend_config(
        base_config=detector_backend_config,
        role="detector",
        overrides=paddle_runtime_overrides,
    )
    with _managed_ocr_backend(
        config,
        allow_hf_auto_cpu_fallback=False,
        verbose=verbose,
    ) as (backend, _):
        option_texts = _recognize_prepared_inputs(
            prepared_inputs,
            backend=backend,
            verbose=verbose,
            branch_label="detector-p2_meaningful_temp0",
            cancel_event=cancel_event,
        )
        for item, option_text in zip(prepared_inputs, option_texts, strict=True):
            baseline_text = baseline_by_index[item.index]
            if baseline_text == option_text:
                continue
            ratio = _prepared_aspect_ratio(item)
            diff = assess_difference(
                baseline_text,
                option_text,
                profile=DEFAULT_TEXT_DIFF_PROFILE,
            )
            if not diff.meaningful:
                continue
            detector_records.append(
                HybridDetectorRecord(
                    index=item.index,
                    raw_index=item.raw_index,
                    window_id=item.window_id,
                    start_ms=_timedelta_to_ms(item.start),
                    end_ms=_timedelta_to_ms(item.end),
                    detector_branch="p2_meaningful_temp0",
                    shape="tall" if _prepared_is_tall(item) else "wide",
                    ratio=ratio,
                    option_role="detector",
                    baseline_text=baseline_text,
                    option_text=option_text,
                    diff_label=diff.label,
                    meaningful=diff.meaningful,
                    char_error_rate=diff.char_error_rate,
                    source_tags=("p2_meaningful_temp0",),
                    alternate_source_kind="temp0_repeat",
                )
            )
    return detector_records


def _merge_detector_surface_records(
    *,
    primary_records: list[HybridDetectorRecord],
    extra_records: list[HybridDetectorRecord],
) -> list[HybridDetectorRecord]:
    merged_records = list(primary_records)
    record_index = {record.index: idx for idx, record in enumerate(merged_records)}
    for record in extra_records:
        existing_idx = record_index.get(record.index)
        if existing_idx is None:
            record_index[record.index] = len(merged_records)
            merged_records.append(record)
            continue
        existing = merged_records[existing_idx]
        merged_records[existing_idx] = replace(
            existing,
            source_tags=_merge_source_tags(existing.source_tags, record.source_tags),
        )
    return merged_records


def _merge_source_tags(*tag_groups: tuple[str, ...]) -> tuple[str, ...]:
    merged: list[str] = []
    for tags in tag_groups:
        for tag in tags:
            if tag not in merged:
                merged.append(tag)
    return tuple(merged)


def _build_dominant_family_addon_records(
    *,
    prepared_inputs: list[_PreparedOCRInput],
    baseline_texts: list[str],
    s1_detector_records: list[HybridDetectorRecord],
) -> tuple[str | None, list[HybridDetectorRecord]]:
    dominant_family_stats = _select_dominant_kanji_family(
        prepared_inputs=prepared_inputs,
        baseline_texts=baseline_texts,
        s1_detector_records=s1_detector_records,
    )
    if dominant_family_stats is None:
        return None, []
    dominant_family = dominant_family_stats.family

    disagreement_indices = {record.index for record in s1_detector_records}
    addon_records: list[HybridDetectorRecord] = []
    for item, baseline_text in zip(prepared_inputs, baseline_texts, strict=True):
        if item.index in disagreement_indices or not baseline_text:
            continue
        family_swap = _build_family_pair_swap_text(baseline_text, dominant_family)
        if family_swap is None:
            continue
        option_text, current_char, alternate_char = family_swap
        ratio = _prepared_aspect_ratio(item)
        diff = assess_difference(
            baseline_text,
            option_text,
            profile=DEFAULT_TEXT_DIFF_PROFILE,
        )
        addon_records.append(
            HybridDetectorRecord(
                index=item.index,
                raw_index=item.raw_index,
                window_id=item.window_id,
                start_ms=_timedelta_to_ms(item.start),
                end_ms=_timedelta_to_ms(item.end),
                detector_branch="dominant_family_addon",
                shape="tall" if _prepared_is_tall(item) else "wide",
                ratio=ratio,
                option_role="dominant-family-addon",
                baseline_text=baseline_text,
                option_text=option_text,
                diff_label=diff.label,
                meaningful=diff.meaningful,
                char_error_rate=diff.char_error_rate,
                source_tags=("dominant_family_addon",),
                alternate_source_kind="family_pair_swap",
                dominant_family=dominant_family,
                family_current_char=current_char,
                family_alternate_char=alternate_char,
                family_support_rows=dominant_family_stats.support_rows,
                family_pure_rows=dominant_family_stats.pure_rows,
                family_mixed_rows=dominant_family_stats.mixed_rows,
                family_agreement_rows=dominant_family_stats.agreement_rows,
            )
        )
    return dominant_family, addon_records


def _select_dominant_kanji_family(
    *,
    prepared_inputs: list[_PreparedOCRInput],
    baseline_texts: list[str],
    s1_detector_records: list[HybridDetectorRecord],
) -> _KanjiFamilyCandidateStats | None:
    candidates = _collect_kanji_family_candidate_stats(
        prepared_inputs=prepared_inputs,
        baseline_texts=baseline_texts,
        s1_detector_records=s1_detector_records,
    )
    eligible = [
        candidate
        for candidate in candidates
        if candidate.support_rows >= KANJI_FAMILY_MIN_COUNT
        and candidate.pure_rows >= 1
        and candidate.agreement_rows >= 1
        and candidate.agreement_rows
        <= candidate.support_rows * MAX_FAMILY_AGREEMENT_ROWS_PER_SUPPORT_ROW
    ]
    if not eligible:
        return None

    eligible.sort(
        key=lambda candidate: (
            -candidate.support_rows,
            -candidate.pure_rows,
            candidate.mixed_rows,
            candidate.agreement_rows,
            candidate.family,
        )
    )
    best = eligible[0]
    if len(eligible) == 1:
        return best
    second = eligible[1]
    if _family_selection_rank(best) == _family_selection_rank(second):
        return None
    return best


def _family_selection_rank(candidate: _KanjiFamilyCandidateStats) -> tuple[int, int, int, int]:
    return (
        candidate.support_rows,
        candidate.pure_rows,
        -candidate.mixed_rows,
        -candidate.agreement_rows,
    )


def _collect_kanji_family_candidate_stats(
    *,
    prepared_inputs: list[_PreparedOCRInput],
    baseline_texts: list[str],
    s1_detector_records: list[HybridDetectorRecord],
) -> list[_KanjiFamilyCandidateStats]:
    support_rows: Counter[str] = Counter()
    pure_rows: Counter[str] = Counter()
    mixed_rows: Counter[str] = Counter()

    for record in s1_detector_records:
        families = sorted(
            set(
                _iter_single_char_kanji_replace_families(
                    record.baseline_text,
                    record.option_text,
                )
            )
        )
        if not families:
            continue
        for family in families:
            support_rows[family] += 1
        if len(families) == 1:
            pure_rows[families[0]] += 1
        else:
            for family in families:
                mixed_rows[family] += 1

    if not support_rows:
        return []

    disagreement_indices = {record.index for record in s1_detector_records}
    agreement_rows: Counter[str] = Counter()
    candidate_families = tuple(sorted(support_rows))
    for item, baseline_text in zip(prepared_inputs, baseline_texts, strict=True):
        if item.index in disagreement_indices or not baseline_text:
            continue
        for family in candidate_families:
            if _build_family_pair_swap_text(baseline_text, family) is not None:
                agreement_rows[family] += 1

    return [
        _KanjiFamilyCandidateStats(
            family=family,
            support_rows=support_rows[family],
            pure_rows=pure_rows[family],
            mixed_rows=mixed_rows[family],
            agreement_rows=agreement_rows[family],
        )
        for family in candidate_families
    ]


def _iter_single_char_kanji_replace_families(
    baseline_text: str,
    option_text: str,
) -> Iterator[str]:
    matcher = difflib.SequenceMatcher(a=baseline_text, b=option_text)
    for tag, i1, i2, j1, j2 in matcher.get_opcodes():
        if tag != "replace":
            continue
        left = baseline_text[i1:i2]
        right = option_text[j1:j2]
        if len(left) != 1 or len(right) != 1 or left == right:
            continue
        if not (_is_kanji_char(left) and _is_kanji_char(right)):
            continue
        yield "".join(sorted(left + right))


def _build_family_pair_swap_text(
    baseline_text: str,
    family: str,
) -> tuple[str, str, str] | None:
    family_chars = tuple(family)
    if len(family_chars) != 2:
        return None
    hits = [char for char in baseline_text if char in family_chars]
    if not hits:
        return None
    unique_hits = set(hits)
    if len(unique_hits) != 1:
        return None
    current_char = hits[0]
    alternate_char = family_chars[1] if current_char == family_chars[0] else family_chars[0]
    swapped = baseline_text.replace(current_char, alternate_char)
    if swapped == baseline_text:
        return None
    return swapped, current_char, alternate_char


def _is_kanji_char(text: str) -> bool:
    if len(text) != 1:
        return False
    codepoint = ord(text)
    return (
        0x3400 <= codepoint <= 0x4DBF
        or 0x4E00 <= codepoint <= 0x9FFF
        or 0xF900 <= codepoint <= 0xFAFF
        or 0x20000 <= codepoint <= 0x2A6DF
        or 0x2A700 <= codepoint <= 0x2B73F
        or 0x2B740 <= codepoint <= 0x2B81F
        or 0x2B820 <= codepoint <= 0x2CEAF
        or 0x2CEB0 <= codepoint <= 0x2EBEF
        or 0x30000 <= codepoint <= 0x3134F
    )


def _apply_conservative_corrections(
    *,
    prepared_inputs: list[_PreparedOCRInput],
    detector_records: list[HybridDetectorRecord],
    corrector_config: CorrectorConfig,
    runtime_binary_path: Path | None,
    runtime_host: str,
    verbose: bool,
    cancel_event: threading.Event | None = None,
) -> list[ConservativeCorrectionRecord]:
    _raise_if_conversion_cancelled(cancel_event, stage="correction")
    if not detector_records:
        return []

    if corrector_config.mode is CorrectorMode.QWEN_LOCAL:
        return _apply_local_qwen_corrections(
            prepared_inputs=prepared_inputs,
            detector_records=detector_records,
            corrector_config=corrector_config,
            runtime_binary_path=runtime_binary_path,
            runtime_host=runtime_host,
            verbose=verbose,
            cancel_event=cancel_event,
        )
    if corrector_config.mode is CorrectorMode.GEMINI:
        return _apply_gemini_corrections(
            prepared_inputs=prepared_inputs,
            detector_records=detector_records,
            corrector_config=corrector_config,
            verbose=verbose,
            cancel_event=cancel_event,
        )
    raise AssertionError(f"unhandled corrector mode: {corrector_config.mode}")


def _apply_local_qwen_corrections(
    *,
    prepared_inputs: list[_PreparedOCRInput],
    detector_records: list[HybridDetectorRecord],
    corrector_config: CorrectorConfig,
    runtime_binary_path: Path | None,
    runtime_host: str,
    verbose: bool,
    cancel_event: threading.Event | None = None,
) -> list[ConservativeCorrectionRecord]:
    if corrector_config.local_model_path is None or corrector_config.local_mmproj_path is None:
        raise RuntimeError("qwen-local correction requires explicit corrector model and mmproj paths")

    resolved_runtime = _resolve_qwen_runtime_overrides(corrector_config.local_runtime_overrides)
    correction_inputs = [prepared_inputs[record.index] for record in detector_records]
    corrector_backend_config = OCRBackendConfig(
        engine=OCREngine.LLAMA_SERVER,
        model_id=str(corrector_config.local_model_path),
        model_path=corrector_config.local_model_path,
        mmproj_path=corrector_config.local_mmproj_path,
        max_new_tokens=LOCAL_QWEN_MAX_NEW_TOKENS,
        local_files_only=True,
        role="corrector",
        prompt_text=STRICT_OCR_V1_PROMPT,
        profile=resolved_runtime.profile,
        binary_path=runtime_binary_path,
        host=runtime_host,
        port=resolved_runtime.port,
        threads=resolved_runtime.threads,
        threads_batch=resolved_runtime.threads_batch,
        ctx_size=resolved_runtime.ctx_size,
        n_predict=resolved_runtime.n_predict,
        reasoning=resolved_runtime.reasoning,
        gpu_layers=resolved_runtime.gpu_layers,
        no_mmproj_offload=resolved_runtime.no_mmproj_offload,
        startup_timeout_sec=resolved_runtime.startup_timeout_sec,
    )
    with _managed_ocr_backend(
        corrector_backend_config,
        allow_hf_auto_cpu_fallback=False,
        verbose=verbose,
    ) as (corrector_backend, _):
        corrector_texts = _recognize_prepared_inputs(
            correction_inputs,
            backend=corrector_backend,
            verbose=verbose,
            branch_label="corrector-qwen-local",
            cancel_event=cancel_event,
        )

    corrector_name = corrector_name_for_config(corrector_config)
    records: list[ConservativeCorrectionRecord] = []
    for detector_record, corrector_text in zip(detector_records, corrector_texts, strict=True):
        _raise_if_conversion_cancelled(cancel_event, stage="Qwen correction")
        prompt_style = corrector_prompt_for_shape(corrector_config, detector_record.shape)[1]
        records.append(
            _build_correction_record(
                detector_record=detector_record,
                corrector_name=corrector_name,
                corrector_prompt_style=prompt_style,
                corrector_text=corrector_text,
                corrector_reasoning_content="",
            )
        )
    return records


def _log_runtime_selection(*, engine: OCREngine, runtime_used: str) -> None:
    if engine is OCREngine.HF:
        logger.info("using HF device: %s", runtime_used)
        return
    logger.info("using llama-server runtime profile: %s", runtime_used)


def _apply_gemini_corrections(
    *,
    prepared_inputs: list[_PreparedOCRInput],
    detector_records: list[HybridDetectorRecord],
    corrector_config: CorrectorConfig,
    verbose: bool,
    cancel_event: threading.Event | None = None,
) -> list[ConservativeCorrectionRecord]:
    prepared_by_index = {item.index: item for item in prepared_inputs}
    corrector_name = corrector_name_for_config(corrector_config)
    records: list[ConservativeCorrectionRecord] = []
    key_to_unique_index: dict[Any, int] = {}
    unique_records: list[HybridDetectorRecord] = []
    record_to_unique_index: list[int] = []
    unique_group_sizes: list[int] = []

    for detector_record in detector_records:
        _raise_if_conversion_cancelled(cancel_event, stage="Gemini correction")
        prepared = prepared_by_index[detector_record.index]
        key = (_prepared_identity_key(prepared), detector_record.shape)
        unique_index = key_to_unique_index.get(key)
        if unique_index is None:
            unique_index = len(unique_records)
            key_to_unique_index[key] = unique_index
            unique_records.append(detector_record)
            unique_group_sizes.append(0)
        unique_group_sizes[unique_index] += 1
        record_to_unique_index.append(unique_index)

    prompt_styles_by_unique_index = [
        corrector_prompt_for_shape(corrector_config, detector_record.shape)[1]
        for detector_record in unique_records
    ]
    unique_responses = _collect_gemini_correction_responses(
        unique_records=unique_records,
        prepared_by_index=prepared_by_index,
        corrector_config=corrector_config,
        verbose=verbose,
        cancel_event=cancel_event,
    )
    fallback_count = sum(1 for outcome in unique_responses if outcome.status == "fallback_baseline")
    if fallback_count:
        logger.warning(
            "Gemini corrector degraded to baseline for %d row(s) after request failures",
            fallback_count,
        )
    for detector_record, unique_index in zip(detector_records, record_to_unique_index, strict=True):
        _raise_if_conversion_cancelled(cancel_event, stage="Gemini correction")
        outcome = unique_responses[unique_index]
        if outcome.status == "fallback_baseline":
            records.append(
                _build_failed_correction_record(
                    detector_record=detector_record,
                    corrector_name=corrector_name,
                    corrector_prompt_style=prompt_styles_by_unique_index[unique_index],
                    error_message=outcome.error_message,
                )
            )
            continue
        records.append(
            _build_correction_record(
                detector_record=detector_record,
                corrector_name=corrector_name,
                corrector_prompt_style=outcome.prompt_style,
                corrector_text=outcome.corrector_text,
                corrector_reasoning_content=outcome.reasoning_content,
            )
        )
    return records


class _GeminiAbortEvent(threading.Event):
    """Let workers observe user cancellation without marking a failed job cancelled."""

    def __init__(self, cancel_event: threading.Event | None) -> None:
        super().__init__()
        self._cancel_event = cancel_event

    def is_set(self) -> bool:
        return super().is_set() or (self._cancel_event is not None and self._cancel_event.is_set())

    def wait(self, timeout: float | None = None) -> bool:
        if self._cancel_event is None:
            return super().wait(timeout)
        # Wait directly on the user signal, checking for peer failures between waits.
        deadline = None if timeout is None else time.monotonic() + timeout
        while not self.is_set():
            remaining = 0.1 if deadline is None else deadline - time.monotonic()
            if remaining <= 0:
                return False
            self._cancel_event.wait(min(remaining, 0.1))
        return True


def _collect_gemini_correction_responses(
    *,
    unique_records: list[HybridDetectorRecord],
    prepared_by_index: dict[int, _PreparedOCRInput],
    corrector_config: CorrectorConfig,
    verbose: bool,
    cancel_event: threading.Event | None = None,
) -> list[_GeminiCorrectionOutcome]:
    if not unique_records:
        return []

    worker_count = _gemini_parallel_worker_count(
        corrector_config=corrector_config,
        unique_record_count=len(unique_records),
    )
    if verbose:
        logger.info(
            "running Gemini corrector: unique_rows=%s workers=%s",
            len(unique_records),
            worker_count,
        )
    abort_event = _GeminiAbortEvent(cancel_event) if worker_count >= 2 else cancel_event

    def run_record(detector_record: HybridDetectorRecord) -> _GeminiCorrectionOutcome:
        with _cancellable_request(cancel_event, stage="Gemini correction"):
            return _run_gemini_correction_task(
                detector_record=detector_record,
                prepared=prepared_by_index[detector_record.index],
                corrector_config=corrector_config,
                verbose=verbose,
                abort_event=abort_event,
            )

    if worker_count < 2:
        return [run_record(record) for record in unique_records]

    assert abort_event is not None
    unique_responses: list[_GeminiCorrectionOutcome | None] = [None] * len(unique_records)
    with ThreadPoolExecutor(max_workers=worker_count, thread_name_prefix="istots-gemini") as executor:
        # Keep only the active batch in flight. A cancelled job must never start queued requests.
        future_to_index = {}
        next_index = 0
        try:
            while next_index < len(unique_records) or future_to_index:
                while next_index < len(unique_records) and len(future_to_index) < worker_count:
                    _raise_if_conversion_cancelled(cancel_event, stage="Gemini correction")
                    future = executor.submit(run_record, unique_records[next_index])
                    future_to_index[future] = next_index
                    next_index += 1
                done, _ = wait(future_to_index, return_when=FIRST_COMPLETED)
                for future in done:
                    unique_responses[future_to_index.pop(future)] = future.result()
        except BaseException:
            abort_event.set()
            for future in future_to_index:
                future.cancel()
            raise
    return [response for response in unique_responses if response is not None]


def _run_gemini_correction_task(
    *,
    detector_record: HybridDetectorRecord,
    prepared: _PreparedOCRInput,
    corrector_config: CorrectorConfig,
    verbose: bool,
    abort_event: threading.Event | None,
) -> _GeminiCorrectionOutcome:
    if verbose:
        logger.info(
            "running Gemini corrector: row=%s branch=%s shape=%s",
            detector_record.index,
            detector_record.detector_branch,
            detector_record.shape,
        )
    try:
        corrector_text, prompt_style, reasoning_content = request_gemini_correction(
            config=corrector_config,
            image=_prepared_image(prepared),
            shape=detector_record.shape,
            verbose=verbose,
            abort_event=abort_event,
        )
    except GeminiRequestFailedError as exc:
        return _GeminiCorrectionOutcome(
            corrector_text="",
            prompt_style=corrector_prompt_for_shape(corrector_config, detector_record.shape)[1],
            reasoning_content="",
            status="fallback_baseline",
            error_message=exc.reason,
        )
    return _GeminiCorrectionOutcome(
        corrector_text=corrector_text,
        prompt_style=prompt_style,
        reasoning_content=reasoning_content,
        status="applied",
    )


def _gemini_parallel_worker_count(
    *,
    corrector_config: CorrectorConfig,
    unique_record_count: int,
) -> int:
    max_workers = max(1, corrector_config.gemini_max_workers)
    if unique_record_count < max(1, corrector_config.gemini_parallel_min_rows):
        return 1
    return min(unique_record_count, max_workers)


def _build_correction_record(
    *,
    detector_record: HybridDetectorRecord,
    corrector_name: str,
    corrector_prompt_style: str,
    corrector_text: str,
    corrector_reasoning_content: str,
) -> ConservativeCorrectionRecord:
    if not isinstance(corrector_text, str) or not corrector_text.strip():
        return _build_failed_correction_record(
            detector_record=detector_record,
            corrector_name=corrector_name,
            corrector_prompt_style=corrector_prompt_style,
            error_message="empty_or_incomplete_correction",
        )
    anchor_rows = build_focus_context(detector_record.baseline_text, detector_record.option_text)
    merged = apply_union_anchor_merge(
        detector_record.baseline_text,
        corrector_text,
        anchor_rows,
    )
    if not merged.merged_text.strip():
        return _build_failed_correction_record(
            detector_record=detector_record,
            corrector_name=corrector_name,
            corrector_prompt_style=corrector_prompt_style,
            error_message="empty_merged_text",
        )
    return ConservativeCorrectionRecord(
        index=detector_record.index,
        raw_index=detector_record.raw_index,
        window_id=detector_record.window_id,
        start_ms=detector_record.start_ms,
        end_ms=detector_record.end_ms,
        detector_branch=detector_record.detector_branch,
        shape=detector_record.shape,
        ratio=detector_record.ratio,
        option_role=detector_record.option_role,
        baseline_text=detector_record.baseline_text,
        option_text=detector_record.option_text,
        diff_label=detector_record.diff_label,
        meaningful=detector_record.meaningful,
        char_error_rate=detector_record.char_error_rate,
        anchor_count=len(anchor_rows),
        corrector_name=corrector_name,
        corrector_prompt_style=corrector_prompt_style,
        corrector_text=corrector_text,
        conservative_merged_text=merged.merged_text,
        applied_op_count=len(merged.applied_ops),
        raw_changed=corrector_text != detector_record.baseline_text,
        merged_changed=merged.merged_text != detector_record.baseline_text,
        corrector_reasoning_content=corrector_reasoning_content,
        corrector_status="applied",
        corrector_error="",
    )


def _build_failed_correction_record(
    *,
    detector_record: HybridDetectorRecord,
    corrector_name: str,
    corrector_prompt_style: str,
    error_message: str,
) -> ConservativeCorrectionRecord:
    anchor_rows = build_focus_context(detector_record.baseline_text, detector_record.option_text)
    return ConservativeCorrectionRecord(
        index=detector_record.index,
        raw_index=detector_record.raw_index,
        window_id=detector_record.window_id,
        start_ms=detector_record.start_ms,
        end_ms=detector_record.end_ms,
        detector_branch=detector_record.detector_branch,
        shape=detector_record.shape,
        ratio=detector_record.ratio,
        option_role=detector_record.option_role,
        baseline_text=detector_record.baseline_text,
        option_text=detector_record.option_text,
        diff_label=detector_record.diff_label,
        meaningful=detector_record.meaningful,
        char_error_rate=detector_record.char_error_rate,
        anchor_count=len(anchor_rows),
        corrector_name=corrector_name,
        corrector_prompt_style=corrector_prompt_style,
        corrector_text="",
        conservative_merged_text=detector_record.baseline_text,
        applied_op_count=0,
        raw_changed=False,
        merged_changed=False,
        corrector_reasoning_content="",
        corrector_status="fallback_baseline",
        corrector_error=error_message,
    )


def _is_tall_subtitle_image(image: Image.Image) -> bool:
    width, height = image.size
    if width <= 0:
        return False
    return (float(height) / float(width)) >= TALL_SUBTITLE_RATIO_THRESHOLD


def _build_window_text_segment(prepared: _PreparedOCRInput, text: str) -> _WindowTextSegment | None:
    if not text:
        return None

    end = prepared.end
    if end <= prepared.start:
        end = prepared.start + timedelta(milliseconds=1)

    return _WindowTextSegment(
        start=prepared.start,
        end=end,
        text=text,
        window_id=prepared.window_id,
        left=prepared.left,
        top=prepared.top,
        right=prepared.right,
        bottom=prepared.bottom,
    )


def _timedelta_to_ms(value: timedelta) -> int:
    return int(round(value.total_seconds() * 1000.0))


def _build_subtitle_entries(
    segments: list[_WindowTextSegment],
    srt_policy: str,
) -> list[SubtitleEntry]:
    if srt_policy == "safe":
        return _merge_window_segments(segments)
    if srt_policy == "overlap":
        return _overlap_window_segments(segments)
    raise ValueError(f"unsupported srt policy: {srt_policy}")


def _clean_window_segments(segments: list[_WindowTextSegment]) -> list[_WindowTextSegment]:
    return [
        _WindowTextSegment(
            start=segment.start,
            end=segment.end,
            text=segment.text.strip(),
            window_id=segment.window_id,
            left=segment.left,
            top=segment.top,
            right=segment.right,
            bottom=segment.bottom,
        )
        for segment in segments
        if segment.text.strip() and segment.end > segment.start
    ]


def _merge_window_segments(segments: list[_WindowTextSegment]) -> list[SubtitleEntry]:
    cleaned = _clean_window_segments(segments)
    if not cleaned:
        return []

    boundaries = sorted({segment.start for segment in cleaned} | {segment.end for segment in cleaned})
    entries: list[SubtitleEntry] = []

    for index in range(len(boundaries) - 1):
        start = boundaries[index]
        end = boundaries[index + 1]
        if end <= start:
            continue

        active = [
            segment
            for segment in cleaned
            if segment.start < end and segment.end > start
        ]
        if not active:
            continue

        active.sort(key=lambda segment: (segment.top, segment.left, segment.right, segment.window_id))
        lines: list[str] = []
        seen: set[str] = set()
        for segment in active:
            if segment.text in seen:
                continue
            lines.append(segment.text)
            seen.add(segment.text)
        if not lines:
            continue

        text = "\n".join(lines)
        if entries and entries[-1].end == start and entries[-1].text == text:
            entries[-1].end = end
            continue

        entries.append(
            SubtitleEntry(
                index=len(entries) + 1,
                start=start,
                end=end,
                text=text,
            )
        )

    for index, entry in enumerate(entries, start=1):
        entry.index = index
    return entries


def _overlap_window_segments(segments: list[_WindowTextSegment]) -> list[SubtitleEntry]:
    cleaned = _clean_window_segments(segments)
    cleaned.sort(
        key=lambda segment: (
            segment.start,
            segment.top,
            segment.left,
            segment.right,
            segment.window_id,
            segment.end,
        )
    )
    return [
        SubtitleEntry(
            index=index,
            start=segment.start,
            end=segment.end,
            text=segment.text,
        )
        for index, segment in enumerate(cleaned, start=1)
    ]


def _percent(current: int, total: int) -> float:
    if total <= 0:
        return 0.0
    return (current / total) * 100.0


def _progress_label(current: int, total: int) -> str:
    if total > 0:
        return f"{current}/{total} ({_percent(current, total):.1f}%)"
    return f"{current}"
