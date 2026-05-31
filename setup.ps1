# Setup script for dl_sem6_project

Write-Host "========================================" -ForegroundColor Cyan
Write-Host "Deep Learning Project Setup" -ForegroundColor Cyan
Write-Host "========================================" -ForegroundColor Cyan

# Check if Python is installed
Write-Host "`nChecking Python installation..." -ForegroundColor Yellow
try {
    python --version
} catch {
    Write-Host "Python not found! Please install Python 3.8+" -ForegroundColor Red
    exit 1
}

# Create virtual environment
Write-Host "`nCreating virtual environment..." -ForegroundColor Yellow
if (Test-Path "venv") {
    Write-Host "Virtual environment already exists. Skipping creation." -ForegroundColor Green
} else {
    python -m venv venv
    Write-Host "Virtual environment created." -ForegroundColor Green
}

# Activate virtual environment
Write-Host "`nActivating virtual environment..." -ForegroundColor Yellow
.\venv\Scripts\Activate.ps1

# Install dependencies
Write-Host "`nInstalling dependencies..." -ForegroundColor Yellow
pip install -r requirements.txt

Write-Host "`n========================================" -ForegroundColor Green
Write-Host "Setup Complete!" -ForegroundColor Green
Write-Host "========================================" -ForegroundColor Green
Write-Host "`nNext steps:" -ForegroundColor Cyan
Write-Host "1. Review README.md for workflow details" -ForegroundColor White
Write-Host "2. Edit src/train.py to configure architecture" -ForegroundColor White
Write-Host "3. Run: python src/train.py" -ForegroundColor White
Write-Host "   Or use: jupyter notebook notebooks/exploration.ipynb" -ForegroundColor White
Write-Host "`nVirtual environment is active and ready!" -ForegroundColor Green
