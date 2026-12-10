# ASR Workflow Unified V2.4.1 — Progress Display Hotfix

**Release staging branch:** `release/v2.4.1`  
**Base version:** V2.4.0  
**Checkpoint identity compatibility:** 2.3.3

## Release status

This branch publishes the V2.4.1 release notes, build verification, source-file manifest and package checksum.

**The ZIP binary is not attached to this branch or to the GitHub Releases page yet.** The GitHub connection used to prepare this branch can commit repository files but does not expose a release-asset upload operation. The repository owner can complete the release by following [UPLOAD_RELEASE_ASSET_MANUALLY.md](UPLOAD_RELEASE_ASSET_MANUALLY.md) and attaching the locally generated ZIP.

Local package filename: `ASR_workflow_v2_4_1_Progress_Hotfix.zip`  
Package size: 38,454 bytes  
SHA-256: `dd044afd3f7554467ef13e2c01f9e0dd170b73e20386f53ed63a7810302e285b`

## What changed

V2.4.1 restores live CrispASR progress output in the Windows CMD workflow.

1. Unified ASR model commands explicitly pass CrispASR's `-pp` progress option.
2. Inner and outer process wrappers forward carriage-return progress updates immediately instead of waiting for LF line endings.
3. Console output remains visible while normalized progress updates are also written to searchable log lines.

The patch replaces four files:

- `ASR_workflow.py`
- `ASR_workflow.bat`
- `run_logged.py`
- `process_stream.py`

## Install

1. Exit any running ASR workflow.
2. Extract the ZIP into `D:\\software\\ASR_workbench`.
3. Overwrite the four files listed above.
4. Keep your existing `ASR_config.json`; no config merge is required.
5. Start the next run normally, for example:

```cmd
ASR_workflow.bat --thread 14 "D:\\path\\video.mp4" Japanese
```

## Compatibility and verification

- No audio preparation, ASR decoding, VAD, QA, translation or checkpoint identity behavior is intentionally changed.
- Identity compatibility remains `2.3.3`.
- Offline test suite, progress-output tests, ZIP CRC and SHA-256 checks passed.
- A real Windows CMD + CrispASR 0.8.57 + Intel Arc/Vulkan run was not performed in the build environment; verify live rendering on the target Windows machine.

See [RELEASE_NOTES_V2_4_1.md](RELEASE_NOTES_V2_4_1.md) and [BUILD_VERIFICATION_V2_4_1.md](BUILD_VERIFICATION_V2_4_1.md).
