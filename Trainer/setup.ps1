# Create an isolated Python 3.14 environment for Non's.
$ErrorActionPreference = "Stop"
$Venv = Join-Path $PSScriptRoot ".venv"

$PythonCommand = $null
$PythonPrefix = @()

if (Get-Command py -ErrorAction SilentlyContinue) {
    & py -3.14 -c "import sys; assert sys.version_info[:2] == (3, 14)"
    if ($LASTEXITCODE -eq 0) {
        $PythonCommand = "py"
        $PythonPrefix = @("-3.14")
    }
}

if (-not $PythonCommand -and (Get-Command python3.14 -ErrorAction SilentlyContinue)) {
    & python3.14 -c "import sys; assert sys.version_info[:2] == (3, 14)"
    if ($LASTEXITCODE -eq 0) { $PythonCommand = "python3.14" }
}

if (-not $PythonCommand) {
    Write-Host "Python 3.14 was not found through the py launcher or python3.14 command." -ForegroundColor Yellow
    $Candidate = Read-Host "Paste the full path to python.exe for Python 3.14"
    if (-not (Test-Path -LiteralPath $Candidate)) { throw "The supplied python.exe path does not exist." }
    & $Candidate -c "import sys; assert sys.version_info[:2] == (3, 14)"
    if ($LASTEXITCODE -ne 0) { throw "The selected interpreter is not Python 3.14." }
    $PythonCommand = $Candidate
}

if (-not (Test-Path -LiteralPath $Venv)) {
    & $PythonCommand @PythonPrefix -m venv $Venv
    if ($LASTEXITCODE -ne 0) { throw "Could not create the virtual environment." }
}

$VenvPython = Join-Path $Venv "Scripts\python.exe"
& $VenvPython -m pip install --upgrade pip
if ($LASTEXITCODE -ne 0) { throw "Could not upgrade pip." }

Write-Host ""
Write-Host "Virtual environment is ready: $VenvPython" -ForegroundColor Green
Write-Host "Next: install the CUDA-enabled PyTorch command from https://pytorch.org/get-started/locally/"
Write-Host "Select Windows / Pip / Python / a CUDA build, then run the generated command with:"
Write-Host ('& "' + $VenvPython + '" -m pip install <the-selector-command>')
Write-Host "Do not install a CPU-only build if you want to train on the NVIDIA GPU."
