# Moves the autobot from this PC to a cloud server, learned state included, and starts it there.
#
#   .\deploy\push_to_server.ps1 -Server ubuntu@203.0.113.10 -Key $HOME\.ssh\oracle.key
#   .\deploy\push_to_server.ps1 -Server ubuntu@203.0.113.10 -Key ... -Tailscale    # phone access
#   .\deploy\push_to_server.ps1 -Server ... -CodeOnly                               # later code updates
#
# Only ONE copy of the bot should run, so by default this stops the bot on this PC (and its
# autostart) before taking the snapshot. If anything fails, it tells you how to restart it here.
param(
    [Parameter(Mandatory = $true)][string]$Server,   # user@address, e.g. ubuntu@1.2.3.4
    [string]$Key = "",                                # private key file from your cloud provider
    [switch]$Tailscale,                               # private dashboard access from your phone
    [switch]$CodeOnly,                                # update code, keep the server's state
    [switch]$KeepLocal                                # do not stop the bot on this PC (not advised)
)
# Native tools (ssh, scp, taskkill) write normal notices such as "Connection closed" to stderr;
# Windows PowerShell 5.1 would treat those as fatal under "Stop". Exit codes decide instead.
$ErrorActionPreference = "Continue"
$root = Split-Path -Parent $PSScriptRoot
$state = if ($env:AUTOBOT_STATE) { $env:AUTOBOT_STATE } else { Join-Path $env:LOCALAPPDATA "autobot\state" }
$sshArgs = @("-o", "StrictHostKeyChecking=accept-new", "-o", "ServerAliveInterval=30")
if ($Key) { $sshArgs += @("-i", $Key) }

Write-Host "== checking the server connection"
& ssh @sshArgs -o BatchMode=yes $Server "uname -m && (sudo -n true && echo sudo-ok)"
if ($LASTEXITCODE -ne 0) { throw "Cannot log in to $Server with that key (or sudo needs a password)." }

$stoppedLocal = $false
if (-not $CodeOnly -and -not $KeepLocal) {
    Write-Host "== stopping the bot on this PC (only one copy may run)"
    Unregister-ScheduledTask -TaskName "Autobot" -Confirm:$false -ErrorAction SilentlyContinue
    & (Join-Path $root "scripts\stop_bot.ps1")
    $stoppedLocal = $true
}

$tmp = Join-Path $env:TEMP "autobot_push"
Remove-Item $tmp -Recurse -Force -ErrorAction SilentlyContinue
New-Item -ItemType Directory $tmp | Out-Null
try {
    $py = Join-Path $root ".venv\Scripts\python.exe"
    Write-Host "== packing code"
    & $py (Join-Path $root "deploy\pack.py") code (Join-Path $tmp "autobot_code.tgz")
    if ($LASTEXITCODE -ne 0) { throw "packing code failed" }
    $files = @((Join-Path $tmp "autobot_code.tgz"))
    $remote = "--code /tmp/autobot_code.tgz"

    if (-not $CodeOnly) {
        Write-Host "== packing learned state from $state"
        & $py (Join-Path $root "deploy\pack.py") state $state (Join-Path $tmp "autobot_state.tgz")
        if ($LASTEXITCODE -ne 0) { throw "packing state failed" }
        $files += (Join-Path $tmp "autobot_state.tgz")
        $remote += " --state /tmp/autobot_state.tgz"
    }
    $envFile = Join-Path $root ".env"
    if (Test-Path $envFile) {
        Copy-Item $envFile (Join-Path $tmp "autobot.env")
        $files += (Join-Path $tmp "autobot.env")
        $remote += " --env /tmp/autobot.env"
    }
    if ($Tailscale) { $remote += " --tailscale" }

    Write-Host "== uploading ($([math]::Round(($files | Get-Item | Measure-Object Length -Sum).Sum / 1MB)) MB)"
    & scp @sshArgs @files "${Server}:/tmp/"
    if ($LASTEXITCODE -ne 0) { throw "upload failed" }

    Write-Host "== installing on the server (a few minutes the first time)"
    & ssh @sshArgs -t $Server "mkdir -p /tmp/autobot_setup && tar -xzf /tmp/autobot_code.tgz -C /tmp/autobot_setup deploy/setup_server.sh && sudo bash /tmp/autobot_setup/deploy/setup_server.sh $remote; rc=`$?; rm -f /tmp/autobot.env; exit `$rc"
    if ($LASTEXITCODE -ne 0) { throw "server setup failed" }

    Write-Host ""
    Write-Host "Done. The bot now runs on $Server and keeps running when this PC is off."
    if (-not $Tailscale) { Write-Host "Open the dashboard with:  .\deploy\open_dashboard.ps1 -Server $Server -Key $Key" }
}
catch {
    Write-Host ""
    Write-Host "FAILED: $_" -ForegroundColor Red
    if ($stoppedLocal) {
        Write-Host "The bot on this PC was stopped. To run it here again:" -ForegroundColor Yellow
        Write-Host "  .\scripts\start_bot.ps1; .\scripts\install_autostart.ps1"
    }
    exit 1
}
finally {
    Remove-Item $tmp -Recurse -Force -ErrorAction SilentlyContinue
}
