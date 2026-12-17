
# Starts the worker and the app at http://127.0.0.1:8000
#   powershell -ExecutionPolicy Bypass -File start.ps1
$ErrorActionPreference = "Stop"
$backend = Join-Path $PSScriptRoot "backend"
$frontend = Join-Path $PSScriptRoot "frontend"
$python = Join-Path $backend ".venv\Scripts\python.exe"

Push-Location $frontend
if (-not (Test-Path node_modules)) { npm install }
npm run build
if ($LASTEXITCODE -ne 0) { Pop-Location; throw "Frontend build failed." }
Pop-Location

Push-Location $backend
try {
    & $python -m alembic upgrade head
    if ($LASTEXITCODE -ne 0) { throw "Database migration failed." }
    # A previous start leaves its worker running. Stop those workers so this start
    # loads the current code. This does not stop the API process.
    $stale = @(Get-CimInstance Win32_Process -Filter "Name = 'python.exe'" |
        Where-Object { $_.CommandLine -match '-m app\.worker' })
    foreach ($proc in $stale) {
        & "$env:SystemRoot\System32\taskkill.exe" /F /PID $proc.ProcessId | Out-Null
    }
    if ($stale.Count -gt 0) { Start-Sleep -Seconds 1 }
    # One worker. A second copy exits because the first holds .worker.lock.
    # Stopping this script stops only the worker it started.
    $worker = Start-Process $python -ArgumentList "-m", "app.worker" -WorkingDirectory $backend -PassThru -WindowStyle Hidden
    try {
        & $python -m uvicorn app.main:app --host 127.0.0.1 --port 8000 --timeout-graceful-shutdown 5
    } finally {
        if ($worker -and -not $worker.HasExited) {
            & "$env:SystemRoot\System32\taskkill.exe" /PID $worker.Id /T /F | Out-Null
        }
    }
}
finally { Pop-Location }
