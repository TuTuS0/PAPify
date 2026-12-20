@echo off
setlocal enabledelayedexpansion

REM Move to repository root
cd /d "%~dp0.."

if /i "%~1"=="--console" (
    shift
    goto console_mode
)

REM Launch native WPF GUI launcher (no ugly console window)
start "" powershell.exe -NoProfile -ExecutionPolicy Bypass -WindowStyle Hidden -STA -File "%~dp0launcher_windows.ps1" %*
exit /b 0

:console_mode
echo [PAPify] Detecting GPU...
where nvidia-smi >nul 2>nul
if %errorlevel%==0 (
    for /f "delims=" %%G in ('nvidia-smi --query-gpu^=name^,memory.total --format^=csv^,noheader 2^>nul') do (
        echo [PAPify] CUDA GPU detected: %%G
    )
) else (
    echo [PAPify] No NVIDIA GPU detected. Falling back to CPU mode.
)

set "VENV_DIR=.venv"
set "VENV_PY=%VENV_DIR%\Scripts\python.exe"

where uv >nul 2>nul
if %errorlevel%==0 (
    set "HAS_UV=1"
) else (
    set "HAS_UV=0"
)

if not exist "%VENV_PY%" (
    echo [PAPify] Creating virtual environment in %VENV_DIR%...
    if "%HAS_UV%"=="1" (
        uv venv "%VENV_DIR%"
    ) else (
        python -m venv "%VENV_DIR%"
    )
    if errorlevel 1 (
        echo [PAPify] Failed to create virtual environment.
        exit /b 1
    )
)

"%VENV_PY%" -c "import papify, gradio" >nul 2>nul
if errorlevel 1 (
    echo [PAPify] Installing PAPify with Web UI dependencies...
    if "%HAS_UV%"=="1" (
        uv pip install --python "%VENV_PY%" -e .
    ) else (
        "%VENV_PY%" -m pip install --upgrade pip
        "%VENV_PY%" -m pip install -e .
    )
    if errorlevel 1 (
        echo [PAPify] Dependency installation failed.
        exit /b 1
    )
)

echo [PAPify] Launching Web UI (opening http://127.0.0.1:7860 in your browser)...
"%VENV_PY%" -u app.py %1 %2 %3 %4 %5 %6 %7 %8 %9
