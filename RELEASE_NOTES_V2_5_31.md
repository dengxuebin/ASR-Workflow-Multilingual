# ASR Workflow Unified V2.5.31 Lite — Native Batch Processing

## Added
- Added ASR_batch.bat and ASR_batch.py for directory, wildcard, and multi-source processing.
- Added optional recursive scanning and configurable media extension filters.
- Added deterministic de-duplication and ordered serial execution.
- Added continue-on-error behavior by default, with an optional stop-on-error switch.
- Added JSON batch reports with per-file status, exit code, timestamps, and elapsed time.
- Added dry-run mode and nine discovery/argument unit tests.
- Added a reproducible GitHub Actions workflow that runs compilation, unit tests, help checks, and builds the complete Lite ZIP.

## Preserved
- The existing per-file ASR_workflow.py execution path and all downstream language pipelines.
- Existing per-file checkpoints, QA/Rumble logic, translation repair, subtitle outputs, and resume behavior.
- Single-file usage through ASR_workflow.bat.

## Resource policy
- Batch execution is serial by design to avoid concurrent model/GPU contention.
- The batch wrapper does not alter ASR/VAD/QA parameters or treat VAD as the only audio entry point.

## Package contents
- Complete repository Lite scripts, pipeline source, configuration template, batch launcher, tests, and documentation.
- No user-specific ASR_config.json, model weights, CrispASR/llama.cpp binaries, Vulkan DLLs, FFmpeg binaries, media, user glossary, logs, or runtime checkpoints are included.

## Validation
- Local discovery and parameter tests: 9 passed.
- The clean GitHub Actions build additionally validates Python compilation, tests, CLI help, ZIP CRC, file manifest, and SHA-256.
- The user's Windows / Intel Arc hardware and actual model inference environment are not available in this build environment; end-to-end inference remains to be tested on the target computer.
