@echo off
setlocal EnableExtensions EnableDelayedExpansion
chcp 65001 >nul
set "PYTHONUTF8=1"
set "PYTHONIOENCODING=utf-8"
set "PYTHONUNBUFFERED=1"
set "ASR_NO_PAUSE=1"

REM ============================================================
REM One-click end-to-end test for Japanese / English / Korean.
REM Put this BAT beside ASR_workflow.bat in ASR_workbench.
REM ============================================================

REM Set ASR_TEST_SOURCE_DIR to a folder containing japan.mp4, englishi.mp4, korea.mp4.
REM Default: test_media beside this BAT. Set FFMPEG_EXE to override the FFmpeg path.
set "SOURCE_DIR=%ASR_TEST_SOURCE_DIR%"
if not defined SOURCE_DIR set "SOURCE_DIR=%~dp0test_media"
set "FFMPEG=%FFMPEG_EXE%"
if not defined FFMPEG set "FFMPEG=ffmpeg.exe"
set "ASR_BAT=%~dp0ASR_workflow.bat"

REM Optional command-line overrides:
REM   ASR_Three_Language_Test.bat [start_time] [duration_seconds] [threads] [--re-extract]
REM Example: ASR_Three_Language_Test.bat 00:05:00 120 8 --re-extract
REM Existing non-empty test clips are reused by default so workflow checkpoints
REM remain valid on repeat runs. Add --re-extract to recreate all three clips.
set "START_AT=%~1"
if not defined START_AT set "START_AT=00:01:00"
set "DURATION=%~2"
if not defined DURATION set "DURATION=120"
set "THREADS=%~3"
if not defined THREADS set "THREADS=8"
set "REEXTRACT=0"
if /i "%~4"=="--re-extract" set "REEXTRACT=1"

set "CLIP_JP=%SOURCE_DIR%\japan_test_2min.mkv"
set "CLIP_EN=%SOURCE_DIR%\english_test_2min.mkv"
set "CLIP_KO=%SOURCE_DIR%\korea_test_2min.mkv"
set "SUMMARY=%SOURCE_DIR%\ASR_three_language_test_summary.txt"

 echo.
echo ============================================================
echo ASR - Three-language one-click end-to-end test
echo ============================================================
echo Source folder : "%SOURCE_DIR%"
echo Extract start : %START_AT%
echo Clip duration : %DURATION% seconds
echo Threads       : %THREADS%
if "%REEXTRACT%"=="1" (echo Clip mode     : Re-extract all clips) else (echo Clip mode     : Reuse existing clips; extract only when missing)
echo.

REM --- Preflight ---
if not exist "%ASR_BAT%" (
    echo ERROR: ASR_workflow.bat was not found beside this script:
    echo        "%ASR_BAT%"
    echo Put this test BAT beside ASR_workflow.bat in your ASR_workbench folder.
    goto :FATAL
)

if not exist "%SOURCE_DIR%\japan.mp4" (
    echo ERROR: Missing source: "%SOURCE_DIR%\japan.mp4"
    goto :FATAL
)
if not exist "%SOURCE_DIR%\englishi.mp4" (
    echo ERROR: Missing source: "%SOURCE_DIR%\englishi.mp4"
    goto :FATAL
)
if not exist "%SOURCE_DIR%\korea.mp4" (
    echo ERROR: Missing source: "%SOURCE_DIR%\korea.mp4"
    goto :FATAL
)

if not exist "%FFMPEG%" (
    where ffmpeg.exe >nul 2>&1
    if errorlevel 1 (
        echo ERROR: FFmpeg not found at:
        echo        "%FFMPEG%"
        echo Nor was ffmpeg.exe found in PATH.
        goto :FATAL
    ) else (
        set "FFMPEG=ffmpeg.exe"
    )
)

if not exist "%SOURCE_DIR%" (
    echo ERROR: Source folder does not exist: "%SOURCE_DIR%"
    goto :FATAL
)

REM --- Initialise summary ---
(
    echo ASR three-language test summary
    echo ============================================
    echo Started: %DATE% %TIME%
    echo Source folder: %SOURCE_DIR%
    echo Start offset: %START_AT%
    echo Duration seconds: %DURATION%
    echo Threads: %THREADS%
    echo.
) > "%SUMMARY%"

REM --- Reuse existing clips, or extract them if missing/invalid ---
echo [1/3] Preparing Japanese 2-minute clip...
set "JP_READY=0"
if exist "%CLIP_JP%" if "%REEXTRACT%"=="0" (
    for %%F in ("%CLIP_JP%") do if %%~zF GTR 0 set "JP_READY=1"
)
if "!JP_READY!"=="1" (
    echo Reusing existing clip: "%CLIP_JP%"
) else (
    del /q "%CLIP_JP%" 2>nul
    "%FFMPEG%" -y -ss "%START_AT%" -i "%SOURCE_DIR%\japan.mp4" -t %DURATION% -map 0:v:0 -map 0:a:0 -c copy -sn -dn -avoid_negative_ts make_zero "%CLIP_JP%"
    if errorlevel 1 (set "JP_READY=0") else (
        set "JP_READY=1"
        if not exist "%CLIP_JP%" set "JP_READY=0"
        if exist "%CLIP_JP%" for %%F in ("%CLIP_JP%") do if %%~zF LEQ 0 set "JP_READY=0"
    )
)
if "!JP_READY!"=="0" echo FAILED: Japanese clip could not be prepared.

echo [2/3] Preparing English 2-minute clip...
set "EN_READY=0"
if exist "%CLIP_EN%" if "%REEXTRACT%"=="0" (
    for %%F in ("%CLIP_EN%") do if %%~zF GTR 0 set "EN_READY=1"
)
if "!EN_READY!"=="1" (
    echo Reusing existing clip: "%CLIP_EN%"
) else (
    del /q "%CLIP_EN%" 2>nul
    "%FFMPEG%" -y -ss "%START_AT%" -i "%SOURCE_DIR%\englishi.mp4" -t %DURATION% -map 0:v:0 -map 0:a:0 -c copy -sn -dn -avoid_negative_ts make_zero "%CLIP_EN%"
    if errorlevel 1 (set "EN_READY=0") else (
        set "EN_READY=1"
        if not exist "%CLIP_EN%" set "EN_READY=0"
        if exist "%CLIP_EN%" for %%F in ("%CLIP_EN%") do if %%~zF LEQ 0 set "EN_READY=0"
    )
)
if "!EN_READY!"=="0" echo FAILED: English clip could not be prepared.

echo [3/3] Preparing Korean 2-minute clip...
set "KO_READY=0"
if exist "%CLIP_KO%" if "%REEXTRACT%"=="0" (
    for %%F in ("%CLIP_KO%") do if %%~zF GTR 0 set "KO_READY=1"
)
if "!KO_READY!"=="1" (
    echo Reusing existing clip: "%CLIP_KO%"
) else (
    del /q "%CLIP_KO%" 2>nul
    "%FFMPEG%" -y -ss "%START_AT%" -i "%SOURCE_DIR%\korea.mp4" -t %DURATION% -map 0:v:0 -map 0:a:0 -c copy -sn -dn -avoid_negative_ts make_zero "%CLIP_KO%"
    if errorlevel 1 (set "KO_READY=0") else (
        set "KO_READY=1"
        if not exist "%CLIP_KO%" set "KO_READY=0"
        if exist "%CLIP_KO%" for %%F in ("%CLIP_KO%") do if %%~zF LEQ 0 set "KO_READY=0"
    )
)
if "!KO_READY!"=="0" echo FAILED: Korean clip could not be prepared.

REM --- Run each language even if another language fails ---
echo.
echo ============================================================
echo [4/6] Japanese full workflow
echo ============================================================
if "!JP_READY!"=="1" (
    call "%ASR_BAT%" "%CLIP_JP%" Japanese --thread %THREADS% --translation on --translation-auto-repair on --translation-auto-repair-rounds 3
    set "JP_RC=!ERRORLEVEL!"
) else (
    set "JP_RC=90"
    echo SKIPPED: Japanese clip was not created.
)
echo Japanese exit code: !JP_RC!

 echo.
echo ============================================================
echo [5/6] English full workflow
echo ============================================================
if "!EN_READY!"=="1" (
    call "%ASR_BAT%" "%CLIP_EN%" English --thread %THREADS% --translation on --translation-auto-repair on --translation-auto-repair-rounds 3
    set "EN_RC=!ERRORLEVEL!"
) else (
    set "EN_RC=90"
    echo SKIPPED: English clip was not created.
)
echo English exit code: !EN_RC!

 echo.
echo ============================================================
echo [6/6] Korean full workflow
echo ============================================================
if "!KO_READY!"=="1" (
    call "%ASR_BAT%" "%CLIP_KO%" Korean --thread %THREADS% --translation on --translation-auto-repair on --translation-auto-repair-rounds 3
    set "KO_RC=!ERRORLEVEL!"
) else (
    set "KO_RC=90"
    echo SKIPPED: Korean clip was not created.
)
echo Korean exit code: !KO_RC!

REM --- Final summary ---
(
    echo.
    echo Results
    echo ============================================
    echo Japanese clip: %CLIP_JP%
    echo Japanese exit code: !JP_RC!
    echo English clip: %CLIP_EN%
    echo English exit code: !EN_RC!
    echo Korean clip: %CLIP_KO%
    echo Korean exit code: !KO_RC!
    echo.
    echo PASS requires ASR + QA/Rumble + complete Chinese translation + bilingual SRT.
    echo Exit code 0 means every required stage reported complete.
    echo Exit code 5 means translation is still incomplete; checkpoints are retained for resume.
    echo Exit code 90 means extraction failed and that language was skipped.
    echo Check each workflow's runtime summary and run folder for detailed results.
    echo Completed: %DATE% %TIME%
) >> "%SUMMARY%"

echo.
echo ============================================================
echo THREE-LANGUAGE TEST SUMMARY
echo ============================================================
echo Japanese exit code: !JP_RC!
echo English exit code : !EN_RC!
echo Korean exit code  : !KO_RC!
echo.
echo Summary file:
echo "%SUMMARY%"
echo.
echo Extracted test clips:
echo "%CLIP_JP%"
echo "%CLIP_EN%"
echo "%CLIP_KO%"
echo.
echo Each ASR workflow also prints its own per-stage and total runtime.
echo Check its output folder for SRT, JSON, bilingual subtitles and report.html.
echo ============================================================

if not "!JP_RC!"=="0" goto :SOME_FAILED
if not "!EN_RC!"=="0" goto :SOME_FAILED
if not "!KO_RC!"=="0" goto :SOME_FAILED

echo PASS: All three languages completed ASR, QA/Rumble, full Chinese translation and bilingual SRT validation.
pause
exit /b 0

:SOME_FAILED
echo FAIL: At least one language did not complete every required stage.
echo Exit code 5 specifically means Chinese translation is still partial or its final SRT audit failed.
echo The other languages were still tested; review translation_report.txt and workflow logs, then rerun the same command to resume only unfinished translation cues.
pause
exit /b 1

:FATAL
echo.
echo Test could not start. Correct the path or missing-file problem above.
pause
exit /b 2
