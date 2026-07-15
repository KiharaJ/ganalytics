# Convenience launcher for AVAP (Windows / PowerShell).
# Usage:  .\run.ps1            # start the dev server
#         .\run.ps1 -Test      # run the test suite
param([switch]$Test)

$ErrorActionPreference = "Stop"
$py = ".\.venv\Scripts\python.exe"

if (-not (Test-Path $py)) {
    Write-Host "Creating virtual environment..." -ForegroundColor Cyan
    py -3.13 -m venv .venv
    & $py -m pip install --upgrade pip
    & $py -m pip install -r requirements.txt
}

if ($Test) {
    & $py -m pytest -q
} else {
    Write-Host "Starting AVAP at http://127.0.0.1:8077  (dashboard '/', API docs '/docs')" -ForegroundColor Green
    & $py -m uvicorn app.main:app --reload --host 127.0.0.1 --port 8077
}
