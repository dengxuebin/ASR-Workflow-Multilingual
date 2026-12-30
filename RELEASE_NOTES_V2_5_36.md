# ASR Workflow Unified V2.5.36 Lite — Batch Preflight

## Added
- The batch runner now reads and validates the active `ASR_config.json` exactly once before starting the first media item.
- Required executables, language-specific models, shared QA scripts and explicitly configured FFmpeg paths are resolved through the same dependency function used by the single-file workflow.
- Missing dependencies are aggregated into one preflight report; the batch exits before launching any file, rather than repeating identical errors for every item.
- Invalid JSON or a non-object config file is reported clearly before any batch child process starts.
- When `ASR_config.json` is absent, the preflight explicitly reports that built-in defaults are being used; missing default paths are listed together.

## Fixed / Preserved
- V2.5.35 bracketed-filename routing fix is retained.
- `ASR_workflow.bat` supports multiple paths/wildcards and single directory/wildcard batch routing.
- Original single-file dependency validation now shares the same required-path function.
- Serial file execution, per-file checkpoints, QA/Rumble, translation, continue-on-error and batch summary behavior remain unchanged.
- Dry-run continues to list matched files and commands without starting models.

## Validation
- Adds tests for aggregation of all missing dependencies, invalid JSON detection, and successful validation against a complete test configuration.
- CI checks Python compilation, full unit suite, CLI help/version, ZIP CRC, required package entries, manifest and SHA-256.
