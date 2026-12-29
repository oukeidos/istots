# IStoTS: Image Subtitles to Text Subtitles

`istots` converts Blu-ray `SUP` subtitles into `SRT` with PaddleOCR-VL 1.8.
It can select likely OCR errors for correction with local Qwen4 or cloud
Gemini, and mask Japanese furigana before recognition.

![IStoTS desktop file picker](docs/images/desktop.png)

## Installation from Source

Install Python 3.11 or newer and `uv`. For the default OCR engine, install
[`llama-server`](https://github.com/ggml-org/llama.cpp) and add it to your
`PATH` or set `ISTOTS_LLAMA_SERVER_PATH` to the executable.

Run these commands in a terminal before using the GUI or CLI. The final
step downloads and verifies the OCR models that both use.

```bash
git clone https://github.com/oukeidos/istots.git
cd istots
uv sync
uv run istots setup
```

## Basic Conversion

### Desktop GUI

```bash
uv run --extra gui istots-gui
```

Drop a SUP file onto the window or click **+**. Use **Save as** to change
the suggested SRT path, then click **Convert**. Use the gear to change
OCR, correction or output settings. If the destination becomes unavailable
or another file takes its name during conversion, choose **Save as…** to
save the completed subtitles elsewhere. The GUI keeps them in memory
until you clear the selection, open another file or close the window.

### Command Line

```bash
uv run istots input.sup output.srt
```

Both interfaces use local OCR by default. See [Optional Setup](#optional-setup)
for other engines and automatic correction.

A conversion with no readable subtitles or no usable OCR text fails without
writing an empty SRT. The CLI can replace existing outputs after confirmation
or with `--force`. Files that appear after the initial check are protected.
On POSIX systems, saving a new file requires a destination that supports
hard links within the same directory.

## Optional Setup

### Custom Paddle GGUF

To use a custom repository, install the bundle and select it in the
environment that launches the CLI or GUI. Replace `org/paddle-gguf` with
your Hugging Face repository ID.

```bash
uv run istots setup --gguf-model-id org/paddle-gguf
export ISTOTS_GGUF_MODEL_ID=org/paddle-gguf
uv run istots input.sup output.srt
```

In PowerShell, use `$env:ISTOTS_GGUF_MODEL_ID = "org/paddle-gguf"`.
The repository must contain `PaddleOCR-VL-1.8-GGUF.gguf` and
`PaddleOCR-VL-1.8-GGUF-mmproj.gguf`. You manage its revision and file
hashes. The 1.6 comparison model stays pinned. Unset the variable to use
the default 1.8 bundle again.

### HF Fallback

Run these commands to install or update the Hugging Face OCR backend.

```bash
uv sync --extra hf
uv run istots setup --with-hf-fallback
```

To run OCR without `llama-server`, pass `--engine hf` on the CLI or launch
the GUI with `uv run --extra gui --extra hf istots-gui` and select the
Hugging Face engine in **Settings**. Error detection and correction require
the `llama-server` backend.

HF setup includes Paddle 1.6 for a second read of rows containing ruby
annotations, including when you specify a custom primary model. To use an
existing local 1.6 folder, set `ISTOTS_HF_RUBY_MODEL_ID` to its path.
If the second read is unavailable, check the tagged rows in the SRT. They
retain the primary OCR text.

### Local Qwen Corrector

```bash
uv run istots setup --with-qwen-corrector
```

Setup downloads the two UD-Q4_K_XL shards of Qwen4-35B-A3B and its BF16 vision projector.
Local correction requires sufficient RAM or VRAM.

Custom model IDs or filenames are supported, but their revisions and file
hashes are managed by the user.

### Gemini Cloud Corrector

Store a Gemini API key for cloud correction. The GUI asks for confirmation
before sending selected subtitle images to Google.

```bash
uv run istots auth gemini set
```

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

- `--llama-server-path` overrides `ISTOTS_LLAMA_SERVER_PATH`, `PATH` and
  the local fallback path for the current command.
- `--qwen-no-mmproj-offload`: disable GPU offloading of the Qwen vision
  projector when it causes runtime instability. This may reduce performance.
- `--srt-policy`: use `safe` for conservative subtitle output or `overlap` to
  preserve overlapping cues when supported by your player or editor.

### `auth gemini`

- `status`: check whether usable credentials are available.
- `delete`: remove the Gemini key stored in the local keyring.

## Model Storage

Models use the Hugging Face cache, configured through `HF_HUB_CACHE`,
`HF_HOME` or `XDG_CACHE_HOME`. Setup verifies both Paddle GGUF models and
their vision projectors, then creates a separate 1.8 projector for fast OCR.
Conversion uses the cached models offline. `--force` downloads selected
files again without deleting other cached models. Explicit local model
paths are also supported.

When upgrading from 0.6.0 to 0.6.1, run `uv sync` and `uv run istots setup`
to install the muscgab/manga-ocr-base-CPT-flex runtime and its 444 MB of weights.

Generated projectors use a separate cache configured through
`ISTOTS_DERIVED_MMPROJ_DIR`. Original model files are not modified.

## Environment Variables

| Variable | Purpose |
| --- | --- |
| `ISTOTS_LLAMA_SERVER_PATH` | `llama-server` binary |
| `HF_HUB_CACHE`, `HF_HOME` | Hugging Face model cache |
| `ISTOTS_HF_RUBY_MODEL_ID` | Cached HF model or local folder for ruby rows |
| `ISTOTS_GGUF_MODEL_ID` | Select a cached Paddle GGUF repository for the CLI and GUI |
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
