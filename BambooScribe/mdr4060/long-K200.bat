@echo off
setlocal
cd /d "%~dp0"
echo LONG RUN: 200x sampling, 9,870,000 total optimizer steps.
powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%~dp0mdr4060\start.ps1" -K 200
set "BAMBOO_EXIT=%errorlevel%"
if not "%BAMBOO_EXIT%"=="0" echo Training failed. Read the error above and rerun after fixing it.
if /i not "%~1"=="--no-pause" pause
exit /b %BAMBOO_EXIT%
