$ErrorActionPreference = "Stop"
$Root = $PSScriptRoot
$Venv = Join-Path $Root ".venv"
$Python = $null

if (Get-Command py -ErrorAction SilentlyContinue) {
  & py -3.14 -c "import sys; assert sys.version_info[:2] == (3,14)"
  if ($LASTEXITCODE -eq 0) { $Python = "py"; $Prefix = @("-3.14") }
}
if (-not $Python) {
  $Candidate = Read-Host "Укажи полный путь к python.exe версии 3.14"
  if (-not (Test-Path -LiteralPath $Candidate)) { throw "python.exe не найден." }
  & $Candidate -c "import sys; assert sys.version_info[:2] == (3,14)"
  if ($LASTEXITCODE -ne 0) { throw "Нужен Python 3.14." }
  $Python = $Candidate; $Prefix = @()
}
if (-not (Test-Path $Venv)) {
  & $Python @Prefix -m venv $Venv
  if ($LASTEXITCODE -ne 0) { throw "Не удалось создать .venv." }
}
$VP = Join-Path $Venv "Scripts\python.exe"
& $VP -m pip install --upgrade pip
if ($LASTEXITCODE -ne 0) { throw "Не удалось обновить pip." }
# PyTorch publishes CUDA 12.8 wheels for recent Blackwell GPUs and Windows.
& $VP -m pip install --index-url https://download.pytorch.org/whl/cu128 torch
if ($LASTEXITCODE -ne 0) { throw "Не удалось установить PyTorch CUDA 12.8. Проверь официальный selector pytorch.org/get-started/locally." }
& $VP -m pip install -r (Join-Path $Root "requirements.txt")
if ($LASTEXITCODE -ne 0) { throw "Не удалось установить зависимости интерфейса." }
& $VP (Join-Path $Root "check_gpu.py")
if ($LASTEXITCODE -ne 0) { throw "CUDA тест не пройден. Обучение пока не запускай." }
Write-Host "Готово! Запусти: & '$VP' '$(Join-Path $Root "main.py")'" -ForegroundColor Green
