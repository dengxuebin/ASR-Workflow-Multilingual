# V2.4.1 Progress Hotfix — Build Verification

## Runtime changes

- `ASR_workflow.py`: version bumped to 2.4.1; unified CrispASR ASR commands include `-pp`; inner child-process output forwarding uses immediate chunk reads and preserves raw CR updates on the console.
- `run_logged.py`: outer diagnostics wrapper preserves raw CR updates on the console and writes normalized progress history to the log.
- `process_stream.py`: adds shared `forward_process_output()` helper used by both layers.
- `ASR_workflow.bat`: displays V2.4.1 after completion.

## Tests

- PASS: V2.4.1 `ASR_workflow.py --version`.
- PASS: `ASR_workflow.py --help`.
- PASS: Python bytecode compilation for all runtime modules.
- PASS: model command builder includes exactly one `-pp` for Cohere V2, SenseVoice and Parakeet.
- PASS: CR-only progress updates split across pipe reads are preserved in console output.
- PASS: CR-only progress updates are expanded to searchable lines in saved logs.
- PASS: both inner and outer workflow process readers use the shared live forwarder; no LF-only line iteration remains in the main ASR command path.
- PASS: full V2.4.0 regression test suite plus progress-specific tests.
- PASS: upgrade patch ZIP CRC and SHA-256.

## Not performed

- No actual CrispASR Windows/Vulkan model run in this build environment.
- No native Windows CMD console rendering test; the next local run verifies visual progress display.

## Compatibility

- `IDENTITY_COMPAT_VERSION` remains `2.3.3`.
- No ASR model, audio processing, decoding, VAD, QA or translation algorithm was changed; existing checkpoints remain compatible.
- `ASR_config.json` is neither included nor overwritten.
