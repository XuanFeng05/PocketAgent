@echo off
setlocal
pushd "%~dp0" || exit /b 1
chcp 65001 >nul
title PocketAgent - Signals
".venv\Scripts\python.exe" -X utf8 -B -m app_layer.cli.run_signals
if errorlevel 1 pause
popd
endlocal
