@echo off
chcp 65001 >nul
set "PYTHON=%~dp0.venv\Scripts\python.exe"
if not exist "%PYTHON%" (
  echo Сначала запусти install.bat
  pause
  exit /b 1
)
"%PYTHON%" "%~dp0main.py"
if errorlevel 1 echo Non's Studio завершилась с ошибкой.
