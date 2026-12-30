@echo off
setlocal EnableExtensions
chcp 65001 >nul
set "PYTHONUTF8=1"
set "PYTHONIOENCODING=utf-8"
set "PYTHONUNBUFFERED=1"
if not exist "%~dp0ASR_batch.py" (
 echo ERROR: ASR_batch.py not found beside this BAT: %~dp0ASR_batch.py
 exit /b 2
)
if not exist "%~dp0ASR_workflow.py" (
 echo ERROR: ASR_workflow.py not found beside this BAT: %~dp0ASR_workflow.py
 exit /b 2
)
where python.exe >nul 2>&1
if not errorlevel 1 (
 python "%~dp0ASR_batch.py" %*
) else if exist "%LOCALAPPDATA%\Programs\Python\Python314\python.exe" (
 "%LOCALAPPDATA%\Programs\Python\Python314\python.exe" "%~dp0ASR_batch.py" %*
) else (
 where py.exe >nul 2>&1
 if errorlevel 1 (
  echo ERROR: Python not found. Install Python 3.10+ or add python.exe to PATH.
  exit /b 9009
 )
 py -3 "%~dp0ASR_batch.py" %*
)
set "RC=%ERRORLEVEL%"
echo.
echo ============================================================
echo ASR batch finished. Exit code: %RC%
echo ============================================================
if not defined ASR_NO_PAUSE pause
exit /b %RC%
