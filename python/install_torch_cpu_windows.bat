@echo off
setlocal
cd /d "%~dp0"
echo Installing CPU-only PyTorch for Python 3.11...
py -3.11 -m pip install torch --index-url https://download.pytorch.org/whl/cpu
if errorlevel 1 (
  echo.
  echo CPU PyTorch installation failed.
  pause
  exit /b 1
)
echo.
echo CPU PyTorch installed. Now run install_windows.bat.
pause
