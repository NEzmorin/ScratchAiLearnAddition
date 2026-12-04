@echo off
setlocal
cd /d "%~dp0"
py -3.11 train_transformer_v4.py %*
if errorlevel 1 (
  echo.
  echo Training stopped with an error. Read the message above.
  pause
)
endlocal
