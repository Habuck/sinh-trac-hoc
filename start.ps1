# Easy Kit — start Flask demo (Windows)
# Usage:
#   .\start.ps1
#   .\start.ps1 -AllowTrain
#   .\start.ps1 -Port 8080

param(
  [switch]$AllowTrain,
  [switch]$AutoTrain,
  [int]$Port = 5000,
  [string]$HostAddr = "127.0.0.1"
)

$ErrorActionPreference = "Stop"
$py = $null
foreach ($c in @(
  "python",
  "$env:LOCALAPPDATA\Programs\Python\Python312\python.exe",
  "$env:LOCALAPPDATA\Programs\Python\Python311\python.exe"
)) {
  try {
    if ($c -eq "python") {
      $v = & python -c "import sys; print(sys.executable)" 2>$null
      if ($LASTEXITCODE -eq 0 -and $v) { $py = $v.Trim(); break }
    } elseif (Test-Path $c) { $py = $c; break }
  } catch {}
}
if (-not $py) { throw "Không tìm thấy Python. Cài Python 3.11+ rồi thử lại." }

Set-Location $PSScriptRoot
if ($AllowTrain) { $env:ALLOW_TRAIN = "1" }
if ($AutoTrain)  { $env:AUTO_TRAIN = "1" }
$env:PORT = "$Port"
$env:HOST = $HostAddr
$env:FLASK_DEBUG = "1"

Write-Host "Python: $py"
Write-Host "Open http://${HostAddr}:${Port}  (ALLOW_TRAIN=$($env:ALLOW_TRAIN) AUTO_TRAIN=$($env:AUTO_TRAIN))"
& $py web_app.py
