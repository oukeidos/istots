# Third-Party Notices

This notice accompanies the public `istots` source release. It identifies the
third-party software, optional extras, build-time packaging tools, downloaded
model artifacts, host runtimes, and remote services that may be used with the
current `istots` product surface.

The exact third-party set varies by operating system, Python version,
architecture, and whether the optional `hf` or `gui` extras are installed.

## Notice Basis

This notice reflects the current repository state based on:

- `pyproject.toml`
- `uv.lock`
- the `istots` source tree

## First-Party Software

- `istots` is licensed under the MIT License. See `LICENSE`.

## Direct Python Dependencies Declared By This Project

### Core Runtime

| Package | Locked Version | License | Purpose |
| --- | --- | --- | --- |
| `gguf` | `0.18.0` | MIT | Reads and materializes GGUF mmproj artifacts. |
| `huggingface-hub` | `1.4.1` | Apache | Downloads model artifacts used by setup flows. |
| `keyring` | `25.7.0` | MIT | Stores Gemini API credentials locally. |
| `numpy` | `2.4.2` | `BSD-3-Clause AND 0BSD AND MIT AND Zlib AND CC0-1.0` | Supports parsing and image-processing logic. |
| `Pillow` | `12.1.1` | `MIT-CMU` | Handles image decoding, rendering, and OCR image transport. |
| `torch` | `2.10.0` | `BSD-3-Clause` | Runs muscgab/manga-ocr-base-CPT-flex detection and the optional Hugging Face OCR backend. |
| `safetensors` | `0.7.0` | Apache 2.0 | Loads muscgab/manga-ocr-base-CPT-flex weights. |

### Optional `gui` Extra

| Package | Locked Version | License | Purpose |
| --- | --- | --- | --- |
| `PySide6-Essentials` | `6.12.1` | `LGPL-3.0-only OR GPL-2.0-only OR GPL-3.0-only` | Qt widgets, graphics and file dialogs for the desktop preview. |
| `shiboken6` | `6.12.1` | `LGPL-3.0-only OR GPL-2.0-only OR GPL-3.0-only` | Python binding support installed by PySide6-Essentials. |

### Optional `hf` Extra

| Package | Locked Version | License | Purpose |
| --- | --- | --- | --- |
| `transformers` | `5.1.0` | `Apache 2.0` | Loads the optional Hugging Face OCR model and processor. |

## Locked Supporting Packages

The following packages are currently pinned in `uv.lock` as supporting
dependencies of the declared product surface. They are not all present in every
installation.

### Base Runtime, Setup, Auth, and CLI-Adjacent Support

- `annotated-doc 0.0.4`
- `anyio 4.12.1`
- `backports-tarfile 1.2.0` (`python < 3.12`)
- `certifi 2026.1.4`
- `cffi 2.0.0`
- `charset-normalizer 3.4.7`
- `click 8.3.1`
- `cryptography 46.0.7`
- `filelock 3.24.0`
- `fsspec 2026.2.0`
- `h11 0.16.0`
- `hf-xet 1.2.0`
- `httpcore 1.0.9`
- `httpx 0.28.1`
- `idna 3.11`
- `importlib-metadata 9.0.0` (`python < 3.12`)
- `jaraco-classes 3.4.0`
- `jaraco-context 6.1.2`
- `jaraco-functools 4.4.0`
- `jeepney 0.9.0` (`linux`)
- `markdown-it-py 4.0.0`
- `mdurl 0.1.2`
- `more-itertools 11.0.2`
- `packaging 26.0`
- `pycparser 3.0`
- `PyYAML 6.0.3`
- `pywin32-ctypes 0.2.3` (`win32`)
- `requests 2.33.1`
- `rich 14.3.2`
- `SecretStorage 3.5.0` (`linux`)
- `shellingham 1.5.4`
- `tqdm 4.67.3`
- `typer 0.23.1`
- `typer-slim 0.23.1`
- `typing-extensions 4.15.0`
- `urllib3 2.6.3`
- `zipp 3.23.0` (`python < 3.12`)

### Machine Learning Runtime Support

- `Jinja2 3.1.6`
- `MarkupSafe 3.0.3`
- `mpmath 1.3.0`
- `networkx 3.6.1`
- `regex 2026.1.15`
- `setuptools 70.3.0` (`python >= 3.12`)
- `sympy 1.14.0`
- `tokenizers 0.22.2`
- `triton 3.6.0` (`linux`, `x86_64`)

### Optional CUDA and NVIDIA Runtime Packages

These packages may be present when a CUDA-enabled PyTorch build is installed:

- `cuda-bindings 12.9.4`
- `cuda-pathfinder 1.3.4`
- `nvidia-cublas-cu12 12.8.4.1`
- `nvidia-cuda-cupti-cu12 12.8.90`
- `nvidia-cuda-nvrtc-cu12 12.8.93`
- `nvidia-cuda-runtime-cu12 12.8.90`
- `nvidia-cudnn-cu12 9.10.2.21`
- `nvidia-cufft-cu12 11.3.3.83`
- `nvidia-cufile-cu12 1.13.1.3`
- `nvidia-curand-cu12 10.3.9.90`
- `nvidia-cusolver-cu12 11.7.3.90`
- `nvidia-cusparse-cu12 12.5.8.93`
- `nvidia-cusparselt-cu12 0.7.1`
- `nvidia-nccl-cu12 2.27.5`
- `nvidia-nvjitlink-cu12 12.8.93`
- `nvidia-nvshmem-cu12 3.4.5`
- `nvidia-nvtx-cu12 12.8.90`

### Source Release Build, Test, and Lint Tools

These tools are used for source packaging, verification, and local release
authoring. They are not part of the normal end user runtime as standalone
application dependencies:

| Package | Locked Version | License |
| --- | --- | --- |
| `pytest` | `9.0.2` | MIT |
| `ruff` | `0.15.1` | MIT |
| `iniconfig` | `2.3.0` | MIT |
| `pluggy` | `1.6.0` | MIT |
| `Pygments` | `2.19.2` | `BSD-2-Clause` |
| `colorama` | `0.4.6` | MIT (`win32` only) |

## Host-Provided Build Tools, Runtimes, and Remote Services

| Component | Source | License / Terms | Notes |
| --- | --- | --- | --- |
| `llama-server` runtime binary | User-provided binary obtained from the `llama.cpp` project | The license and notices for the exact upstream `llama.cpp` build you ship, install, or download apply | Required for the primary OCR path, the fast OCR path, and the local Qwen corrector path. This repository does not vendor the binary. Install it separately on the host. |
| Google Generative Language API (`Gemini`) | Remote Google service | Google API and model terms apply | Used only when the Gemini corrector path is enabled. No Gemini SDK or model weights are redistributed by this repository. |

## Downloaded Runtime, Model, and Artifact Sources

`istots` does not vendor the following model files
or derived artifacts in the repository. They are downloaded or materialized
locally when the relevant setup flows are used.

| Artifact | Source | License / Terms | Notes |
| --- | --- | --- | --- |
| HF fallback OCR model | <https://huggingface.co/PaddlePaddle/PaddleOCR-VL-1.8> | `apache-2.0` according to the upstream model card | Used only by the optional `--engine hf` path. |
| Primary OCR GGUF model and base mmproj | <https://huggingface.co/PaddlePaddle/PaddleOCR-VL-1.8-GGUF> | Review the upstream repository and model-card terms at the time of download | Used by the retained primary local OCR path. |
| Derived fast OCR mmproj | Locally materialized from the official Paddle GGUF base mmproj | Inherits the applicable terms of the upstream source artifact | Created locally by `istots`; not downloaded as a separate upstream file. |
| Detector OCR model and base mmproj | <https://huggingface.co/PaddlePaddle/PaddleOCR-VL-1.6-GGUF> | Review the upstream model-card terms | Confirms disagreements between PaddleOCR-VL 1.8 and muscgab/manga-ocr-base-CPT-flex beyond kana size. |
| Optional local Qwen corrector model and mmproj | <https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF> | Review the upstream repository and model-card terms at the time of download | Used only when the optional local Qwen corrector assets are installed. |
| Optional pinned `gguf-py` snapshot fallback | <https://github.com/ggml-org/llama.cpp/tree/94ca829b6001019622c0f67fcd48e9ec6bd7dce8/gguf-py> | MIT | Used only as a fallback source when the installed `gguf` package is unavailable and the configured source mode allows downloading it. |

## Redistribution Guidance

- Preserve upstream license and notice files for the Python dependencies and model artifacts you redistribute.
- Include notices for optional HF, CUDA, and NVIDIA packages when they are bundled.
- A separately bundled llama-server binary requires notices for that exact upstream build.
- Historical GUI releases retain their own notices. The current preview uses the optional Qt packages listed above.
- Refresh this notice when dependencies, model sources, or bundled runtimes change.

## muscgab/manga-ocr-base-CPT-flex detector

The bundled inference code comes from [manga-ocr-CPT, revision 3a267af](https://github.com/muscgab/manga-ocr-CPT/tree/3a267af89df14d4e399a3a7a82c924eb6eebf3fb). Its Apache-2.0 license and upstream notice accompany the source in `src/istots/_vendor/manga_ocr_cpt/`. Setup downloads the [muscgab/manga-ocr-base-CPT-flex weights](https://huggingface.co/muscgab/manga-ocr-base-CPT-flex) separately. Upstream licenses them under CC BY-NC-SA 4.0 and requires separate permission for commercial use.
