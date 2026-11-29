@echo off
rem Double-click to install sim-softcond (Windows). Needs internet for Python and PyTorch.
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0install.ps1" %*
pause
