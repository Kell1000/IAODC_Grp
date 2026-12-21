$ErrorActionPreference = "Stop"

Set-Location $PSScriptRoot

Write-Host "=== AI FAILURE FORENSICS ===" -ForegroundColor Cyan

if (!(Test-Path ".venv\Scripts\python.exe")) {
    Write-Host "Creating virtual environment..."
    python -m venv .venv

    if ($LASTEXITCODE -ne 0) {
        exit 1
    }
}

$Python = ".\.venv\Scripts\python.exe"

if (!(Test-Path ".env")) {
    Copy-Item ".env.example" ".env"
}

Write-Host "Installing dependencies..."
& $Python -m pip install -r requirements.txt

if ($LASTEXITCODE -ne 0) {
    exit 1
}

Write-Host "Initializing database..."
& $Python -m sdk.database

if ($LASTEXITCODE -ne 0) {
    exit 1
}

Write-Host "Checking system health..."
& $Python health_check.py

if ($LASTEXITCODE -ne 0) {
    Write-Host "System not ready. Check Ollama." -ForegroundColor Red
    exit 1
}

$Port = & $Python -c "from config import STREAMLIT_SERVER_PORT; print(STREAMLIT_SERVER_PORT)"

Write-Host "Starting Streamlit dashboard..." -ForegroundColor Green

& $Python -m streamlit run explorer/app.py --server.port $Port