@echo off
rem Puts a private copy of Python in the "python" folder next to this file.
setlocal
cd /d "%~dp0"
set "URL=https://github.com/astral-sh/python-build-standalone/releases/download/20261215/cpython-3.13.18+20261215-x86_64-pc-windows-msvc-install_only_stripped.tar.gz"
set "HASH=8eeb270d51cc9cd544cb6c314719f170b251859b61016ec7915494d016ef5932"
if exist "python\pythonw.exe" goto packages

echo Downloading Python...
curl.exe -f -L -o python.tar.gz "%URL%" || goto failed
certutil -hashfile python.tar.gz SHA256 | findstr /i "%HASH%" >nul || goto failed
echo Unpacking...
tar.exe -xf python.tar.gz || goto failed
del python.tar.gz

:packages
echo Installing screen control packages...
"python\python.exe" -m pip install --no-warn-script-location pyautogui pillow || goto failed
echo.
echo Done. Run start.bat
pause
exit /b 0

:failed
if exist python.tar.gz del python.tar.gz
echo.
echo Install failed. Check your internet connection and run this again.
pause
exit /b 1