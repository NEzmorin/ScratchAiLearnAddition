@echo off
setlocal
cd /d "%~dp0"

echo ============================================
echo BRAIN LAB - PYTORCH DESKTOP CONSOLE
echo ============================================
echo.

py -3.11 -c "import torch, PySide6, ijson; print('Python dependencies OK'); print('PyTorch:',torch.__version__); print('CUDA:',torch.cuda.is_available()); print('GPU:',torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU backend')"
if errorlevel 1 goto :missing

py -3.11 console_app.py
if errorlevel 1 (
  echo.
  echo Application stopped with an error. Read the traceback above.
  pause
)
endlocal
exit /b 0

:missing
echo.
echo Missing modules. Run install_windows.bat first.
pause
exit /b 1
