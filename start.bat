@echo off
cd /d "%~dp0"
rem Install if Python or the screen control packages are missing
"python\python.exe" -c "import pyautogui, PIL" >nul 2>&1 || call install_python.bat
if not exist "python\pythonw.exe" exit /b 1
start "" "python\pythonw.exe" "ai_hub.pyw"