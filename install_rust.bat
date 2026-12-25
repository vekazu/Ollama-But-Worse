@echo off
rem Puts a private copy of Rust and its C compiler in the "rust" folder next to this file.
setlocal
cd /d "%~dp0"
set "RUSTUP_HOME=%~dp0rust\rustup"
set "CARGO_HOME=%~dp0rust\cargo"
set "URL=https://github.com/brechtsanders/winlibs_mingw/releases/download/16.2.0posix-14.0.0-msvcrt-r2/winlibs-x86_64-posix-seh-gcc-16.2.0-mingw-w64msvcrt-14.0.0-r2.zip"
set "HASH=1b90ec73c96e6905a913746b56fb6b20122422787029810d3afc6a3b440f2322"
if not exist rust mkdir rust

if exist "rust\mingw64\bin\gcc.exe" goto rust
echo Downloading the C compiler (about 270 MB)...
curl.exe -f -L -o rust\mingw.zip "%URL%" || goto failed
certutil -hashfile rust\mingw.zip SHA256 | findstr /i "%HASH%" >nul || goto failed
echo Unpacking...
tar.exe -xf rust\mingw.zip -C rust || goto failed
del rust\mingw.zip

:rust
"%CARGO_HOME%\bin\cargo.exe" -V >nul 2>&1 && goto done
echo Downloading Rust...
curl.exe -f -L -o rust\rustup-init.exe "https://static.rust-lang.org/rustup/dist/x86_64-pc-windows-gnu/rustup-init.exe" || goto failed
rust\rustup-init.exe -y --no-modify-path --profile minimal --default-host x86_64-pc-windows-gnu --default-toolchain 1.99.1 || goto failed
del rust\rustup-init.exe

:done
exit /b 0

:failed
if exist rust\mingw.zip del rust\mingw.zip
echo.
echo Install failed. Check your internet connection and run this again.
exit /b 1