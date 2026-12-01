$ErrorActionPreference = "Stop"
$Python = Join-Path $PSScriptRoot ".venv\Scripts\python.exe"
$App = Join-Path $PSScriptRoot "main.py"
if (-not (Test-Path $Python)) { throw "Python environment not found. Run setup.ps1 first." }
& $Python $App
if ($LASTEXITCODE -ne 0) { Write-Host "Non's Studio exited with code $LASTEXITCODE" -ForegroundColor Red }
