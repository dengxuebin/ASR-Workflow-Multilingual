ASR Workflow V2.1.3.1 - Windows BAT Line Ending Fix
==================================================

This is a packaging/launcher hotfix for V2.1.3.

Cause:
The previous ZIP stored BAT files with LF-only line endings; the test BAT also
contained a UTF-8 BOM. Windows CMD requires Windows-style CRLF line endings for
reliable parsing. This package includes BOM-free CRLF batch files.

Install:
Copy and overwrite ASR_workflow.bat and ASR_三语一键测试.bat in your
ASR_workbench folder.

Three-language test media:
By default, place japan.mp4, englishi.mp4 and korea.mp4 under the test_media
folder beside ASR_三语一键测试.bat. Alternatively set ASR_TEST_SOURCE_DIR.
Set FFMPEG_EXE to override ffmpeg.exe; otherwise it is searched in PATH.

The hotfix does not modify the ASR/translation algorithms or existing outputs.
