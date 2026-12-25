@echo off
rem Builds "AI Hub.exe" next to this file. Installs Rust into the "rust" folder first if needed.
cd /d "%~dp0"
call install_rust.bat || goto failed
set "RUSTUP_HOME=%~dp0rust\rustup"
set "CARGO_HOME=%~dp0rust\cargo"
set "PATH=%~dp0rust\mingw64\bin;%CARGO_HOME%\bin;%PATH%"
set "CARGO_TARGET_X86_64_PC_WINDOWS_GNU_LINKER=%~dp0rust\mingw64\bin\gcc.exe"
echo Building, the first time takes a while...
cargo build --release || goto failed
copy /y "target\release\ai-hub.exe" "AI Hub.exe" >nul || goto failed
echo Done.
pause
exit /b 0
:failed
echo.
echo Build failed.
pause
exit /b 1