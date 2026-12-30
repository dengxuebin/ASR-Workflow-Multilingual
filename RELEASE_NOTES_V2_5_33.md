# ASR Workflow Unified V2.5.33 Lite — Batch Positional Language Compatibility

## Added
- Batch entry now accepts a legacy positional language token after all input sources: `English`, `Japanese`, or `Korean`; aliases `en/ja/ko` and existing localized aliases remain supported.
- The explicit `--language LANGUAGE` form remains supported. The two forms are alternatives; specifying both produces a clear argument error.
- Positional language is accepted before or after batch switches such as `--recursive` and `--thread`, provided it remains before the optional `--` separator for single-file workflow arguments.
- Existing real files/directories whose names exactly match a language token remain input sources. Values supplied to `--thread`, `--extensions`, and `--report-dir` are not interpreted as languages.

## Examples

```cmd
ASR_batch.bat --thread 14 "G:\\movie\\H\\English\\Ashley Lane" English
ASR_batch.bat --thread 14 "G:\\movie\\H\\English\\Ashley Lane" English --recursive
ASR_batch.bat --thread 14 "D:\\Videos" --language English --recursive
ASR_batch.bat --thread 8 "D:\\Videos\\*.mkv" "E:\\Archive\\*.mp4" Japanese
```

## Preserved
- V2.5.32 single-file positional language compatibility and `--language` option.
- Directory, wildcard, multiple-source, recursive scanning, extension filters and duplicate removal.
- Serial execution, continue-on-error default, JSON batch report, per-file logs/checkpoints, QA/Rumble and translation behavior.
- No changes to the ASR/VAD/translation pipeline or model scheduling policy.

## Validation
- Adds regression tests for positional language with one/multiple sources, option ordering, duplicate language syntax, real directories named after a language, and option-value disambiguation.
- GitHub Actions checks Python compilation, full unit suite, CLI help/version, ZIP CRC, required entries, manifest and SHA-256.
- Actual inference on Windows / Intel Arc hardware remains to be verified locally.
