# ASR Workflow Unified V2.5.32 Lite — Unified CLI Parameters

## Added
- Unified single-file and batch command structure: both accept `--thread N` before or after the media path and `--language LANGUAGE`.
- `ASR_workflow.py` accepts `--language English/Japanese/Korean` as an alternative to the original positional language argument.
- `ASR_batch.py` accepts `--thread` / `--threads` directly; the extra `--` forwarding separator is no longer needed for thread count.
- Preserved the former batch syntax with `-- --thread N` for backwards compatibility.
- Added parser tests for both argument orders and the single-file positional compatibility path.

## Preserved
- Directory, wildcard, multiple-source, optional recursive scanning and extension filters.
- Serial execution, continue-on-error default, per-file logs/checkpoints, QA/Rumble and translation behavior.
- Original single-file positional-language syntax and existing downstream language pipelines.

## Unified examples

```cmd
ASR_workflow.bat --thread 14 "G:\movie\H\English\sample.mkv" --language english
ASR_batch.bat --thread 14 "G:\movie\H\English\Ashley Lane" --language english
ASR_batch.bat --thread 14 "G:\movie\H\English\Ashley Lane" --language english --recursive
```

## Validation
- GitHub Actions checks Python compilation, 13 unit tests, both CLI help screens, ZIP CRC, required entries, package manifest and SHA-256.
- Actual inference on Windows / Intel Arc hardware remains to be verified locally.