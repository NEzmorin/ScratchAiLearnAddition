@echo off
setlocal
cd /d "%~dp0"
py -3.11 -m pip install --upgrade pip
if errorlevel 1 goto :error
py -3.11 -m pip install -r requirements.txt
if errorlevel 1 goto :error
echo.
echo Python packages installed.
echo For NVIDIA GPU, install the matching CUDA PyTorch wheel from:
echo https://pytorch.org/get-started/locally/
pause
exit /b 0
:error
echo.
echo Install failed. Install Python 3.11+ and check the error above.
pause
exit /b 1
