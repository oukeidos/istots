# IStoTS: Image Subtitles to Text Subtitles

`istots` converts Blu-ray `SUP` subtitles into `SRT` with PaddleOCR-VL 1.8.
It can select likely OCR errors for correction with local Qwen4 or cloud
Gemini, and mask Japanese furigana before recognition.

## Desktop Preview

![IStoTS desktop file picker](docs/images/desktop.png)

The optional desktop app converts one SUP file at a time. Follow the
[CLI setup](#cli-from-source) below to prepare the runtime and local models.
From the product checkout, launch the app with the GUI extra.

```bash
uv run --extra gui istots-gui
```

Drop a SUP file on the window, click **+**, or press **Ctrl+O**. Select
**Save as** to change the suggested SRT path, then choose **Convert**.
Existing files get a numbered alternative. During OCR the ring shows the
fraction of rows read. Cancellation takes effect at a processing checkpoint.

Use the bottom menu to switch between Standard and Fast OCR. The gear
opens session settings for the engine, correction, Japanese subtitles,
overlapping cues and appearance. Local OCR is the default. Gemini requires
CLI credentials and asks for confirmation before sending images to Google.
For the Hugging Face engine, launch with both `--extra gui` and `--extra hf`.

## CLI From Source

The CLI provides OCR, error detection, local and cloud correction, furigana
masking, and runtime diagnostics.

### Requirements

Clone the repository:

```bash
git clone https://github.com/oukeidos/istots.git
cd istots
```

Install Python 3.11 or newer, `uv`, and a working `llama-server` binary.
The CLI finds the binary through `--llama-server-path`,
`ISTOTS_LLAMA_SERVER_PATH`, `PATH`, or a local fallback path, in that order.
For runtime installation, see the [llama.cpp documentation](https://github.com/ggml-org/llama.cpp).

### Install Python Dependencies

```bash
uv sync
```

### Prepare the Default Runtime

```bash
uv run istots setup
```

When upgrading from 0.6.0 to 0.6.1, run both commands above to install the
muscgab/manga-ocr-base-CPT-flex runtime and its 444 MB of weights. Setup verifies the pinned model
files, including both Paddle GGUF models and their vision projectors, and
creates a separate 1.8 projector for fast OCR.

### Optional Setup

Skip this section for basic OCR. Configure only the additional features you
want to use.

#### HF Fallback

Run these commands to install or update the Hugging Face OCR backend.

```bash
uv sync --extra hf
uv run istots setup --with-hf-fallback
```

Use `--engine hf` to run OCR without `llama-server`. Error detection and
correction require the `llama-server` backend.

#### Local Qwen Corrector

```bash
uv run istots setup --with-qwen-corrector
```

Setup downloads the two UD-Q4_K_XL shards of Qwen4-35B-A3B and its BF16 vision projector.
Local correction requires sufficient RAM or VRAM.

Custom model IDs or filenames are supported, but their revisions and file
hashes are managed by the user.

#### Gemini Cloud Corrector

Store a Gemini API key for cloud correction:

```bash
uv run istots auth gemini set
```

### Basic Conversion

```bash
uv run istots input.sup output.srt
```

This uses the default `llama-server` OCR backend. Detection, correction and
furigana masking are optional. Add `--engine hf` to use the HF backend.

## Core Features

### OCR

The default backend runs PaddleOCR-VL through `llama-server`; HF is available
as an alternative. Fast mode reduces the image resolution budget for wide
subtitle images while keeping tall images on the default path.

```bash
uv run istots input.sup output.srt --ocr-mode fast
```

Fast mode also works with `--engine hf`.

### Automatic Error Correction

Choose a corrector to review subtitles flagged by the detector. The default
detector compares PaddleOCR-VL 1.8 and 1.6. For Japanese tracks, add
`--japanese-detector` to screen subtitles with CPT-flex.

```bash
uv run istots input.sup output.srt --corrector qwen-local
uv run istots input.sup output.srt --corrector gemini
uv run istots input.sup output.srt --corrector gemini --japanese-detector
```

Local correction uses Qwen4 through `llama-server`; cloud correction uses
Gemini 4 Hydrogen (`gemini-4-hydrogen`). Corrections are merged around detected differences to limit edits.

`--detector-mode wider` adds another default read. The optional
`--detector-family-addon` extends candidates using recurring kanji-confusion
patterns.

### Furigana Masking

Furigana are small kana reading guides beside Japanese text.
`--furigana-mask` identifies text components and line structure, then masks
small nearby annotations before OCR. This image-based heuristic can also
remove desired text, so compare outputs when masking affects the result.

```bash
uv run istots input.sup output.srt --furigana-mask
```

### Temporary OCR Image Files

Local OCR may store subtitle crops in temporary files to reduce RAM use.
They are removed after normal completion but can remain after a crash.
To keep images in memory instead:

```bash
uv run istots input.sup output.srt --no-temp-ocr-image-files
```

## Validation and Support Tools

`doctor` checks runtime, authentication and workflow readiness:

```bash
uv run istots doctor runtime paddle
uv run istots doctor auth gemini
uv run istots doctor workflow default --input-sup input.sup
```

`smoke` runs a short conversion check and accepts OCR and correction options:

```bash
uv run istots smoke --input-sup input.sup
```

Smoke and workflow checks use temporary outputs unless configured otherwise.
By default, they remove successful-run artifacts and retain failed-run artifacts.

`auth gemini` manages credentials. Keyring storage keeps the key out of shell
history and project files:

```bash
uv run istots auth gemini set
uv run istots auth gemini status
```

Alternatively, set `GEMINI_API_KEY` in the environment or in an `.env` file.
Register an `.env` file with:

```bash
uv run istots auth gemini env-file set /path/to/.env
```

## Command Reference

Use built-in help for the full command and option list:

```bash
uv run istots --help
uv run istots convert --help
uv run istots setup --help
uv run istots smoke --help
uv run istots doctor --help
uv run istots auth gemini --help
uv run istots materialize-mmproj --help
```

### `convert` and `smoke`

- `--qwen-no-mmproj-offload`: disable GPU offloading of the Qwen vision
  projector when it causes runtime instability. This may reduce performance.
- `--srt-policy`: use `safe` for conservative subtitle output or `overlap` to
  preserve overlapping cues when supported by your player or editor.

### `auth gemini`

- `status`: check whether usable credentials are available.
- `delete`: remove the Gemini key stored in the local keyring.

## Model Storage (CLI)

Models use the Hugging Face cache, configured through `HF_HUB_CACHE`,
`HF_HOME` or `XDG_CACHE_HOME`. Setup downloads and verifies default bundles;
conversion uses installed files offline. `--force` downloads selected files
again without deleting other cached models. Explicit local model paths are
also supported.

Generated projectors use a separate cache configured through
`ISTOTS_DERIVED_MMPROJ_DIR`. Original model files are not modified.

## Environment Variables

| Variable | Purpose |
| --- | --- |
| `ISTOTS_LLAMA_SERVER_PATH` | `llama-server` binary |
| `HF_HUB_CACHE`, `HF_HOME` | Hugging Face model cache |
| `ISTOTS_DERIVED_MMPROJ_DIR` | Generated projectors |
| `ISTOTS_DIAGNOSTICS_ROOT` | Runtime logs under the `state` subdirectory |
| `ISTOTS_SUPPORT_DIR` | Pinned `gguf` support files |
| `ISTOTS_AUTH_CONFIG_PATH` | Local Gemini authentication configuration |
| `GEMINI_API_KEY` | Gemini API key |

## Language Support

PaddleOCR-VL provides multilingual OCR. Qwen4 and Gemini provide optional
correction for detector-selected rows. Language coverage depends on the model
used for each stage; see the official references:

- [PaddleOCR-VL language support](https://www.paddleocr.ai/main/en/version3.x/algorithm/PaddleOCR-VL/PaddleOCR-VL.html)
- [Qwen4 corrector model](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF)
- [Gemini model language support](https://ai.google.dev/gemini-api/docs/models)
