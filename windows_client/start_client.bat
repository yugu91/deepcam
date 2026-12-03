@echo off
setlocal
chcp 65001 >nul
cd /d "%~dp0"

set "VENV_PY=.venv\Scripts\python.exe"

rem ---- 1. Drop a broken venv (e.g. copied from another PC, or its Python was uninstalled)
if exist "%VENV_PY%" (
    "%VENV_PY%" -c "import sys" >nul 2>nul
    if errorlevel 1 (
        echo [Setup] Existing .venv is broken ^(its Python is missing^). Recreating...
        rmdir /s /q .venv
    )
)

rem ---- 2. Create venv if needed, preferring Python 3.13/3.12/3.11/3.10 (best package support)
if exist "%VENV_PY%" goto :deps
call :find_python
if not defined PY_CMD (
    echo [ERROR] Python 3.10+ not found.
    echo Please install Python 3.12 from https://www.python.org/downloads/ and check "Add Python to PATH".
    pause
    exit /b 1
)
echo [Setup] Creating virtual environment with: %PY_CMD%
%PY_CMD% -m venv .venv
if errorlevel 1 (
    echo [ERROR] Failed to create venv.
    pause
    exit /b 1
)

:deps
rem ---- 3. Install dependencies if any are missing
"%VENV_PY%" -c "import cv2, numpy, requests, PIL, pyvirtualcam, tkinter" >nul 2>nul
if errorlevel 1 (
    echo [Setup] Installing dependencies...
    "%VENV_PY%" -m pip install --upgrade pip
    "%VENV_PY%" -m pip install -r requirements.txt
    "%VENV_PY%" -c "import cv2, numpy, requests, PIL, pyvirtualcam, tkinter" >nul 2>nul
    if errorlevel 1 (
        echo.
        echo [ERROR] Failed to install dependencies. See the messages above.
        echo If your Python is very new ^(3.14/3.15^), packages may not support it yet.
        echo Install Python 3.12 from https://www.python.org/downloads/ , then delete the .venv folder and run this again.
        pause
        exit /b 1
    )
)

if not exist "ffmpeg\ffmpeg.exe" (
    where ffmpeg >nul 2>nul
    if errorlevel 1 (
        echo [WARN] ffmpeg\ffmpeg.exe is missing from the client folder and ffmpeg is not in PATH.
        echo Please re-extract the full client package, including the ffmpeg folder.
        echo.
    )
)

echo Starting DeepCam Windows Client...
"%VENV_PY%" face_swap_client.py
if errorlevel 1 pause
exit /b 0

:find_python
set "PY_CMD="
for %%V in (3.13 3.12 3.11 3.10) do (
    if not defined PY_CMD (
        py -%%V -c "import sys" >nul 2>nul && set "PY_CMD=py -%%V"
    )
)
if not defined PY_CMD (
    python -c "import sys; sys.exit(0 if sys.version_info >= (3, 10) else 1)" >nul 2>nul && set "PY_CMD=python"
)
if not defined PY_CMD (
    py -3 -c "import sys; sys.exit(0 if sys.version_info >= (3, 10) else 1)" >nul 2>nul && set "PY_CMD=py -3"
)
exit /b 0
