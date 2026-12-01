@echo off
rem SPDX-License-Identifier: AGPL-3.0-only
rem Starts Palimpsest (Windows). The first time, it installs uv (https://docs.astral.sh/uv/),
rem which then installs Python 3.12 and the libraries in .venv here: a few minutes, about 300 MB.
cd /d "%~dp0"
set "UV=uv"
where uv >nul 2>nul || set "UV=%USERPROFILE%\.local\bin\uv.exe"
if not "%UV%"=="uv" if not exist "%UV%" (
  echo Installing uv, once...
  powershell -NoProfile -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex" || goto failed
)
"%UV%" run --locked python -m palimpsest.start %*
pause
exit /b
:failed
echo Could not install uv.
pause
