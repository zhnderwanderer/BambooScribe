@echo off
setlocal
cd /d "%~dp0"
powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%~dp0gpu4060\start.ps1"
set "BAMBOO_EXIT=%errorlevel%"
if not "%BAMBOO_EXIT%"=="0" echo Training failed. Read the error above and rerun after fixing it.
if /i not "%~1"=="--no-pause" pause
exit /b %BAMBOO_EXIT%
