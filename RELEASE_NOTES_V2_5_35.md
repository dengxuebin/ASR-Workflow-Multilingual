# ASR Workflow Unified V2.5.35 Lite — Bracketed Filename Routing Fix

## Fixed
- A real media file whose name contains square brackets, for example `Family Sinners [16542716].mp4`, is no longer misidentified as a wildcard by the unified `ASR_workflow` entry.
- Existing files take precedence over `glob.has_magic`. Wildcard routing is used only when the path does not already identify a real file.
- Prevents recursive nested batch launches in which each child single-file workflow was incorrectly re-entering ASR_batch and printing the batch header repeatedly.

## Preserved
- Multiple sources and wildcard paths in `ASR_workflow.bat` automatically use serial batch processing.
- Single-file commands, including files with bracketed IDs, use the original single-file ASR output and logging path.
- `--thread`, positional language, `--language`, and forwarded single-file ASR switches remain supported.
- Serial execution, per-file checkpoints, QA/Rumble, translation, continue-on-error and batch JSON reporting remain unchanged.

## Validation
- Adds regression tests for existing bracketed filenames with both positional and option-based language forms.
- The exact two-wildcard batch dry-run integration test remains enabled.
- GitHub Actions validates Python compilation, unit tests, CLI help/version, ZIP CRC, required package entries, manifest and SHA-256.
