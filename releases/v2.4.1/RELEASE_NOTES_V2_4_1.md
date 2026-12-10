# Release Notes — ASR Workflow Unified V2.4.1

Date: 2026-12-10

## V2.4.1 Progress Display Hotfix

This is a focused patch release for V2.4.0. It fixes the disappearance or delayed refresh of CrispASR progress indicators when process output is captured by nested wrappers.

### Fixed

- Add CrispASR `-pp` to commands generated through the unified model command builder.
- Preserve raw carriage-return (CR) progress updates through the inner ASR process reader.
- Preserve live progress updates through the outer logging wrapper.
- Normalize CR-only progress updates into searchable log lines without suppressing console rendering.

### Files

- `ASR_workflow.py`
- `ASR_workflow.bat`
- `run_logged.py`
- `process_stream.py`

### Compatibility

- Base version: V2.4.0
- Identity compatibility version: 2.3.3
- No changes intended to audio processing, model decoding, VAD, QA, translation algorithms or checkpoint identity.
- Existing `ASR_config.json` is not included or overwritten.

### Verification

See `BUILD_VERIFICATION_V2_4_1.md` and `PACKAGE_VALIDATION.txt`.

The package passed offline tests and ZIP/SHA-256 validation. Native Windows CMD rendering and real CrispASR/Vulkan inference still require verification on the target machine.
