from contextlib import contextmanager
import gc

from istots.model_store import CPT_FLEX_BUNDLE, resolve_local_model_path
from istots.ocr.hf_backend import normalize_ocr_text


class _CptBackend:
    def __init__(self, model):
        self.model = model

    def recognize(self, image):
        return normalize_ocr_text(self.model(image.convert("RGB")))


@contextmanager
def cpt_flex_backend(*, profile: str):
    import torch
    from istots._vendor.manga_ocr_cpt import MangaOcrCPT

    folder = resolve_local_model_path(CPT_FLEX_BUNDLE.repo_id)
    device = "cuda" if profile != "cpu" and torch.cuda.is_available() else "cpu"
    with torch.inference_mode():
        backend = _CptBackend(MangaOcrCPT(str(folder), device=device, backend="auto", decoder="fp32"))
        try:
            yield backend
        finally:
            backend.model = None
            if device == "cuda":
                gc.collect()
                torch.cuda.empty_cache()
