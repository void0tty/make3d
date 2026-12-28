@echo off
set PYTHONUTF8=1
"%~dp0.venv\Scripts\python.exe" "%~dp0make3d_windows.py" %*
if "%~1"=="" pause
