# run_all.ps1 - one-command reproduction wrapper (Windows PowerShell 5.1+)
# Usage:
#   powershell -ExecutionPolicy Bypass -File run_all.ps1
#   powershell -ExecutionPolicy Bypass -File run_all.ps1 -ForceDownload
# The real driver is src/run_pipeline.py, which captures UTF-8 output directly
# (avoiding PowerShell 5.1 native-pipeline encoding issues), writes the full
# docs/run_log.txt, runs pytest, and refreshes docs/run_screenshot.png.
param([switch]$ForceDownload)
$ErrorActionPreference = 'Stop'
$env:PYTHONIOENCODING = 'utf-8'
$root = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $root
$python = Join-Path $root '.venv\Scripts\python.exe'
if (-not (Test-Path $python)) { throw 'venv not found: create .venv and install requirements.txt first (see README).' }
$argsList = @('src/run_pipeline.py')
if ($ForceDownload) { $argsList += '--force-download' }
& $python @argsList
if ($LASTEXITCODE -ne 0) { throw "run_all failed (exit=$LASTEXITCODE)" }
