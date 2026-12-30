# ASR Workflow Unified V2.5.34 Lite — Multi-source Dispatch in Unified Entry

## Added
- `ASR_workflow.bat` now accepts multiple source paths or wildcard patterns followed by a positional language, and automatically delegates to the serial batch runner.
- A single directory or a single wildcard source plus language also activates batch mode.
- The `--language LANGUAGE` form is supported for multiple sources.
- ASR-specific switches (for example `--rumble off`, `--translation on`) are forwarded to each single-file workflow invocation.
- The dedicated `ASR_batch.bat` / `ASR_batch.py` entry remains available.

## Examples

```cmd
ASR_workflow.bat --thread 14 "D:\\Videos\\*.mkv" "E:\\Archive\\*.mp4" English
ASR_workflow.bat --thread 14 "D:\\Videos\\*.mkv" "E:\\Archive\\*.mp4" --language English
ASR_workflow.bat --thread 14 "D:\\Videos\\*.mkv" "E:\\Archive\\*.mp4" English --rumble off
ASR_workflow.bat --thread 14 "D:\\Videos" English --recursive
```

## Preserved
- Single-file invocation syntax and original single-file ASR workflow.
- Serial execution, deduplication, continue-on-error default, JSON batch report, per-file logs/checkpoints, QA/Rumble and translation pipelines.
- No changes to ASR/VAD coverage or model scheduling policy.

## Validation
- Adds tests for the exact two-wildcard invocation, option-based language, one-wildcard batch mode, directory mode, single-file non-regression and forwarding of ASR-specific options.
- CI checks Python compilation, full unit suite, CLI help/version, ZIP CRC, required package entries, manifest and SHA-256.
- Actual inference on Windows / Intel Arc hardware remains to be verified locally.
