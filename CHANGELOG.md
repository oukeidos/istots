# Changelog

## [0.7.1] - 2026-12-30

- Protects SRT files, detector manifests and correction manifests from unexpected overwrites. Conversion stops if any output fails to sync to disk.
- Lets you retry a failed GUI save under a new name without repeating OCR or paid correction requests. Long filenames no longer leave the GUI showing the wrong input.
- Rejects truncated SUP streams and empty conversions before writing any output, even with `--force`.
- Restores subtitles split across multiple PGS packets and handles forced subtitles separately from cropped images.
- Preserves the original OCR text when Gemini or Qwen returns an unusable correction. Retries interrupted Gemini responses and ignores invalid cached replies.
- Stops new correction requests and retries after cancellation. Requests already in progress may still finish.
- Verifies Gemini key deletion and distinguishes a missing key from a keyring failure.
- Lets the CLI and GUI use a custom Paddle GGUF bundle selected with `ISTOTS_GGUF_MODEL_ID`.
- Includes Paddle 1.6 in HF setup for custom primary models. If a second read is unavailable, conversion keeps the original text and reports how many rows still contain ruby annotations.

## [0.7.0] - 2026-12-27

- Adds an optional desktop app with drag-and-drop SUP to SRT conversion, progress tracking and cancellation.
- Lets you configure OCR, error correction and SRT output in the GUI.
- Uses the selected Gemini model's default temperature unless explicitly set.
- Moves shared setup instructions ahead of GUI and CLI usage in the README.

## [0.6.3] - 2026-12-21

- Sends the image before `OCR:` for both PaddleOCR-VL 1.8 and 1.6. Ruby-tagged subtitles use a single 1.6 retry shared with detection, even without a corrector. HF users should rerun `istots setup --with-hf-fallback` to cache the native 1.6 weights.

## [0.6.2] - 2026-12-10

- Restores PaddleOCR-VL 1.8 and 1.6 comparison as the default for correction and detector manifests. Add `--japanese-detector` to use muscgab/manga-ocr-base-CPT-flex for Japanese subtitles.

## [0.6.1] - 2026-12-10

- Makes muscgab/manga-ocr-base-CPT-flex the default detector alongside PaddleOCR-VL 1.8. Kana-size differences go directly to review, and PaddleOCR-VL 1.6 checks other disagreements. Run `uv sync` and rerun `istots setup` after upgrading to install the detector runtime and weights.

## [0.6.0] - 2026-12-10

- Compares normalized PaddleOCR-VL 1.8 and 1.6 default reads for detection and updates the optional correctors to Qwen4 and Gemini 4 Hydrogen.

- Updates the default OCR model to PaddleOCR-VL 1.8; rerun `istots setup` (add `--with-hf-fallback` if used).

## [0.5.0] - 2026-09-08

- Updates the default OCR model to PaddleOCR-VL 1.6 with pinned assets; rerun `istots setup` (add `--with-hf-fallback` when used) to install them.
- Retires the experimental desktop GUI, Windows installer, and automatic Windows runtime installation. The CLI remains supported; install llama-server separately.
- Stores CLI models in the shared Hugging Face cache while keeping generated projectors separate.

## [0.4.7] - 2026-04-23
- Improves Windows desktop setup by trying approved local runtime fallbacks, reducing repeated blocked launches, and showing clearer failure details when setup cannot finish.

## [0.4.6] - 2026-04-23
- Prevents Windows setup from reusing broken leftover files and verifies downloaded runtime files before use.
- Uses the output path entered by the user in the desktop app instead of falling back to the last suggested save path.
- Clarifies broken Gemini credential settings in command-line checks and Gemini-assisted runs, and stops workflow checks before starting work that is already blocked.

## [0.4.5] - 2026-04-22
- Fixed Windows packaged setup failures caused by inconsistent bundled HTTPS runtime libraries in GitHub-built artifacts.

## [0.4.4] - 2026-04-21
- Fixed a packaged Windows setup crash that could occur during model downloads.

## [0.4.3] - 2026-04-21
- Started automated Windows GitHub release builds for the packaged GUI, portable zip, and installer.
- Added a Windows desktop packaging and installer path so the GUI can be distributed more cleanly on supported systems.
- Improved packaged-app setup and runtime behavior so environment preparation, checks, OCR work, and recovery are more reliable during everyday use.
- Improved packaged GUI feedback by showing the app version and making long setup steps look active instead of stalled.

## [0.4.2] - 2026-04-21
- Made the Windows desktop app much easier to set up by guiding users through downloading the needed local runtime, checking required system components, and confirming that setup finished successfully.
- Simplified setup behavior across the app and command line so supporting model files are prepared more consistently, while removing an advanced tuning option that most users should not need to manage directly.
- Improved reliability when starting, stopping, and recovering the local OCR runtime on Windows, and added focused regression coverage to keep the new setup and readiness flow stable.

## [0.4.1] - 2026-04-20
- Added a bundled desktop app icon so the GUI is easier to recognize in packaged builds.

## [0.4.0] - 2026-04-20
- Added an optional desktop GUI so users can set up the local runtime, check that OCR is ready, and run quick single-file SUP-to-SRT conversions with visible progress instead of relying only on the command line.

## [0.3.6] - 2026-04-20
- Refactored the CLI around shared application services so the upcoming GUI can reuse the same workflows directly with less duplicated logic and easier maintenance.
- Prevented some PGS subtitles from disappearing during finalization so end-of-stream and long-gap cues are kept visible instead of being dropped.
- Made conversion startup more reliable by stopping stuck preprocessing workers with a clear error instead of leaving runs hanging indefinitely.
- Stopped shared `llama-server` startup from hanging forever behind a stuck previous run by failing within the startup timeout and reporting the blocking manager lock details.

## [0.3.5] - 2026-04-19
- Narrowed the default `setup` path to the primary GGUF runtime and made HF fallback provisioning an explicit `--with-hf-fallback` opt-in.
- Pinned the built-in setup model bundles to explicit upstream revisions and verified their downloaded artifacts against repository-maintained SHA-256 hashes, while keeping custom setup values available as user-managed paths.
- Kept managed `llama-server` traffic on a dedicated internal request host so wildcard bind settings no longer force health checks and OCR requests onto the exposed bind address.
- Switched the project to the release `gguf==0.18.0` package, accepted installed `gguf` packages directly for mmproj work, and kept the pinned snapshot only as an explicit fallback source.
- Removed auto-created `smoke` and `doctor workflow` temporary artifact directories after successful runs, while keeping failed runs and explicit smoke output directories available for inspection.
- Aligned the root CLI `smoke` help text with the current explicit `--input-sup` requirement so the top-level help no longer advertises a bundled sample default.
- Rejected invalid detector-related `smoke` flag combinations with smoke-specific errors so wrapper validation no longer leaks the hidden convert-only `--detector-output` flag.
- Clarified the README onboarding flow so `uv sync` remains the dependency-install step and `istots setup` is described as runtime-asset provisioning only.
- Consolidated the repository's helper utilities under `scripts/`, including the image comparison GUI and batch export tools, so Git now tracks them consistently.

## [0.3.4] - 2026-04-18
- Reduced memory pressure, improved safety for local OCR runs on constrained systems, and gave users clearer control over temporary OCR image handling.

## [0.3.3] - 2026-04-16
- Blocked avoidable output mistakes in `convert` and `smoke`, and required more explicit smoke inputs.
- Hardened local setup and runtime management so routine maintenance is less likely to touch files or processes outside the intended workspace.
- Fixed Paddle runtime diagnosis so doctor checks return structured results instead of crashing mid-report.
- Hardened generated outputs and local cache state so interrupted writes are less likely to leave broken files behind.
- Improved Gemini correction throughput and kept conversions moving when the API is slow or unstable.

## [0.3.2] - 2026-04-14
- Reduced repeated OCR work across identical subtitle images so conversions can finish with less wasted compute.
- Reduced a runaway main OCR failure mode where the model could repeat irrelevant text until token limits were exhausted, so bad recognitions are less likely to overwhelm the result.

## [0.3.1] - 2026-04-14
- Improved subtitle extraction on complex multi-window PGS streams so more real-world layouts are reconstructed correctly before OCR.
- Reduced the cost of furigana masking so batches with heavy furigana can run faster without changing the intended masking behavior.

## [0.3.0] - 2026-04-13
- Shifted the product toward a stronger local OCR workflow so higher-quality conversion is available by default, with fallback kept as an explicit backup path.
- Simplified local OCR asset preparation so users can reach a working retained runtime with less manual setup work.
- Added faster review and correction paths so users can balance speed, disagreement checking, and conservative cleanup based on subtitle quality needs.
- Added setup and validation tools so users can confirm the environment is ready before trusting full conversion runs.

## [0.2.0] - 2026-04-05
- Improved subtitle readability by optionally suppressing furigana before OCR when it would otherwise pollute the text output.
- Expanded the converter to handle multi-window subtitle layouts and give users more control over how overlapping cues are written.

## [0.1.0] - 2026-04-05
- Initial release
