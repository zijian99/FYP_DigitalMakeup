$ErrorActionPreference = "Stop"
$RepoRoot = Split-Path -Parent $MyInvocation.MyCommand.Path
$PythonExe = "C:\Users\zijia\miniconda3\envs\digital-makeup\python.exe"

Write-Host "Starting Lumina Studio Backend on http://127.0.0.1:8000 ..."
$backend = Start-Process -FilePath $PythonExe -ArgumentList "-m", "uvicorn", "backend.main:app", "--host", "127.0.0.1", "--port", "8000" -WorkingDirectory $RepoRoot -PassThru

Write-Host "Starting Lumina Studio Frontend on http://127.0.0.1:5173 ..."
$frontend = Start-Process -FilePath "npm.cmd" -ArgumentList "run", "dev" -WorkingDirectory (Join-Path $RepoRoot "frontend") -PassThru

Write-Host ""
Write-Host "Open in your browser: http://127.0.0.1:5173"
Write-Host "Press Ctrl+C or close both windows to stop."

try {
    Wait-Process -Id $backend.Id, $frontend.Id
} finally {
    if (-not $backend.HasExited) { Stop-Process -Id $backend.Id -Force }
    if (-not $frontend.HasExited) { Stop-Process -Id $frontend.Id -Force }
}
