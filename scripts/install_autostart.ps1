# OPTIONAL: registers a Windows scheduled task that runs start_bot.ps1 every time you log on,
# and every 30 minutes as a watchdog (start_bot.ps1 does nothing if the bot is already up).
# Remove it with:  Unregister-ScheduledTask -TaskName "Autobot" -Confirm:$false
$root = Split-Path -Parent $PSScriptRoot
$script = Join-Path $root "scripts\start_bot.ps1"
$action = New-ScheduledTaskAction -Execute "powershell.exe" `
    -Argument "-NoProfile -WindowStyle Hidden -ExecutionPolicy Bypass -File `"$script`""
$logon = New-ScheduledTaskTrigger -AtLogOn -User $env:USERNAME
$watch = New-ScheduledTaskTrigger -Once -At (Get-Date).AddMinutes(1) `
    -RepetitionInterval (New-TimeSpan -Minutes 30)
$settings = New-ScheduledTaskSettingsSet -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries `
    -StartWhenAvailable -ExecutionTimeLimit (New-TimeSpan -Hours 1)
Register-ScheduledTask -TaskName "Autobot" -Action $action -Trigger $logon, $watch `
    -Settings $settings -Description "Autobot MES/MNQ trading research daemon + dashboard" -Force | Out-Null
Write-Host "Autobot will start at logon and is checked every 30 minutes."
