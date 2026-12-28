@echo off
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0setup.ps1" %*
set result=%errorlevel%
if "%~1"=="" pause
exit /b %result%
