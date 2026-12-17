# Stops the daemon (and its research workers) and the dashboard.
# To stop TRADING but keep learning, create a file named STOP_TRADING in the project folder instead.
$root = Split-Path -Parent $PSScriptRoot
$state = if ($env:AUTOBOT_STATE) { $env:AUTOBOT_STATE } else { Join-Path $env:LOCALAPPDATA "autobot\state" }
$ErrorActionPreference = "Continue"
foreach ($name in "daemon", "dashboard") {
    $pidFile = Join-Path $state "$name.pid"
    if (Test-Path $pidFile) {
        $id = Get-Content $pidFile
        if ($id -and (Get-Process -Id $id -ErrorAction SilentlyContinue)) {
            taskkill /PID $id /T /F 2>&1 | Out-Null
            Write-Host "$name stopped (pid $id)"
        }
        Remove-Item $pidFile -ErrorAction SilentlyContinue
    }
}
# Fallback: anything still running from this project's venv (e.g. started without a pid file)
$venv = [regex]::Escape((Join-Path $root ".venv"))
Get-CimInstance Win32_Process -Filter "Name='python.exe'" |
    Where-Object { $_.CommandLine -match "autobot\.(daemon|dashboard)" -and $_.CommandLine -match $venv } |
    ForEach-Object { taskkill /PID $_.ProcessId /T /F 2>&1 | Out-Null; Write-Host "stopped leftover bot process $($_.ProcessId)" }
Start-Sleep -Seconds 1
$left = @(Get-CimInstance Win32_Process -Filter "Name='python.exe'" | Where-Object { $_.CommandLine -match "autobot\.(daemon|dashboard)" })
if ($left.Count) { Write-Host "WARNING: $($left.Count) bot process(es) still running: $($left.ProcessId -join ', ')" -ForegroundColor Yellow }
else { Write-Host "No bot processes running on this PC." }
