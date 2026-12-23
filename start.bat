@echo off
cd /d "%~dp0"
if not exist "python\pythonw.exe" call install_python.bat
if not exist "python\pythonw.exe" exit /b 1
start "" "python\pythonw.exe" "ai_hub.pyw"