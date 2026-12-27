@echo off
title F.R.I.D.A.Y. / J.A.R.V.I.S. - Local HTTP Chat ^& Voice Launcher
cd /d "%~dp0"

echo ================================================================
echo     F.R.I.D.A.Y. / J.A.R.V.I.S. - LOCAL HTTP CHAT ^& VOICE
echo ================================================================
echo Starting Friday web chat + voice mode (uses local llama-server if installed)...
echo.

powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0launch_friday.ps1" %*
if %ERRORLEVEL% NEQ 0 (
    echo.
    echo An error occurred while running Friday.
    pause
)
