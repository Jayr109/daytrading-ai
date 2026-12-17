# Starts the autobot daemon and the dashboard in the background (hidden windows).
# Safe to run twice: it does nothing if they are already running.
$root = Split-Path -Parent $PSScriptRoot
$py = Join-Path $root ".venv\Scripts\python.exe"
$state = if ($env:AUTOBOT_STATE) { $env:AUTOBOT_STATE } else { Join-Path $env:LOCALAPPDATA "autobot\state" }
New-Item -ItemType Directory -Force $state | Out-Null

function Start-AutobotPart($name, $module) {
    $pidFile = Join-Path $state "$name.pid"
    if (Test-Path $pidFile) {
        $old = Get-Content $pidFile -ErrorAction SilentlyContinue
        if ($old -and (Get-Process -Id $old -ErrorAction SilentlyContinue)) {
            Write-Host "$name already running (pid $old)"; return
        }
    }
    $p = Start-Process -FilePath $py -ArgumentList "-m", $module -WorkingDirectory $root `
        -WindowStyle Hidden -PassThru `
        -RedirectStandardOutput (Join-Path $state "$name.out.log") -RedirectStandardError (Join-Path $state "$name.err.log")
    $p.Id | Set-Content $pidFile
    Write-Host "$name started (pid $($p.Id))"
}

Start-AutobotPart "daemon" "autobot.daemon"
Start-AutobotPart "dashboard" "autobot.dashboard"
Write-Host "Dashboard: http://127.0.0.1:8765"
