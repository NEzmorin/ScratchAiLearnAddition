@echo off
setlocal
cd /d "%~dp0"
echo Legacy command-line trainer (Brain v5 / Transformer v4 only).
py -3.11 train_transformer_v4.py %*
if errorlevel 1 (
  echo.
  echo Legacy trainer stopped with an error.
  pause
)
endlocal
