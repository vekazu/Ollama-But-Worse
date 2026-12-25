@echo off
rem Starts AI Hub, building it first if the exe is missing.
cd /d "%~dp0"
if not exist "AI Hub.exe" call build.bat
if exist "AI Hub.exe" start "" "AI Hub.exe"
