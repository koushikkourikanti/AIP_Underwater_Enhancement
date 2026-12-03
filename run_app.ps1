# ============================================================
# AIP UNDERWATER IMAGE ENHANCEMENT
# SMART AUTO-LAUNCHER
# ============================================================

$ErrorActionPreference = "Stop"

Set-Location $PSScriptRoot

$Python = Join-Path $PSScriptRoot ".venv\Scripts\python.exe"
$App = Join-Path $PSScriptRoot "webapp\streamlit_app_premium.py"

if (-not (Test-Path $Python)) {
    Write-Host "Python virtual environment not found." -ForegroundColor Red
    exit 1
}

if (-not (Test-Path $App)) {
    Write-Host "Streamlit application not found." -ForegroundColor Red
    exit 1
}

# Search for an available port
$Port = 8510

while ($Port -le 8520) {

    $Connection = Get-NetTCPConnection `
        -LocalPort $Port `
        -State Listen `
        -ErrorAction SilentlyContinue

    if (-not $Connection) {
        break
    }

    $Port++
}

if ($Port -gt 8520) {
    Write-Host "No available port between 8510 and 8520." -ForegroundColor Red
    exit 1
}

$URL = "http://localhost:$Port"

Write-Host ""
Write-Host "========================================" -ForegroundColor Cyan
Write-Host " AIP UNDERWATER IMAGE ENHANCEMENT" -ForegroundColor Cyan
Write-Host "========================================" -ForegroundColor Cyan

Write-Host "Starting application on port $Port..." -ForegroundColor Green

# Streamlit will open the browser automatically
& $Python -m streamlit run $App `
    --server.port $Port `
    --server.headless false `
    --browser.serverAddress localhost `
    --browser.serverPort $Port