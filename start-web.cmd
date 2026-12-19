@echo off
setlocal
pushd "%~dp0" || exit /b 1

if not exist ".venv\Scripts\cne.exe" (
    echo CNEquity executable missing: .venv\Scripts\cne.exe 1>&2
    popd
    exit /b 1
)

".venv\Scripts\cne.exe" serve %*
set "serve_exit=%errorlevel%"
popd
exit /b %serve_exit%
