@echo off
setlocal
cd /d "%~dp0"

echo ============================================
echo BRAIN LAB - INSTALL DESKTOP DEPENDENCIES
echo ============================================
echo.

py -3.11 --version
if errorlevel 1 goto :python_missing

echo.
echo [1/3] Updating pip...
py -3.11 -m pip install --upgrade pip
if errorlevel 1 goto :failed

echo.
echo [2/3] Installing PySide6 and ijson...
py -3.11 -m pip install -r requirements.txt
if errorlevel 1 goto :failed

echo.
echo [3/3] Checking PyTorch and CUDA...
py -3.11 -c "import torch; print('PyTorch:', torch.__version__); print('CUDA available:', torch.cuda.is_available()); print('GPU:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'not detected - CPU mode')"
if errorlevel 1 goto :torch_missing

py -3.11 -c "import PySide6, ijson, torch; print('All required modules imported successfully.')"
if errorlevel 1 goto :failed

echo.
echo INSTALL COMPLETE.
echo Launch the app with run_windows.bat
echo.
pause
exit /b 0

:python_missing
echo.
echo Python 3.11 x64 was not found.
echo Install Python 3.11.9 and enable "Add python.exe to PATH".
echo Then reopen this file.
pause
exit /b 2

:torch_missing
echo.
echo PyTorch is not installed for Python 3.11.
echo Open https://pytorch.org/get-started/locally/
echo Choose Windows, Pip, Python, and the CUDA version supported by your NVIDIA driver.
echo Install the command shown there, then run this installer again.
echo Do NOT install a random torch wheel: the CUDA build must match the selected platform.
pause
exit /b 3

:failed
echo.
echo Installation failed. Read the error above.
pause
exit /b 1
