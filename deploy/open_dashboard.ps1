# Opens the server's dashboard in your browser through an encrypted SSH tunnel.
# The dashboard never listens on the public internet; this tunnel is the way in from a PC.
#   .\deploy\open_dashboard.ps1 -Server ubuntu@203.0.113.10 -Key $HOME\.ssh\oracle.key
param(
    [Parameter(Mandatory = $true)][string]$Server,
    [string]$Key = "",
    [int]$LocalPort = 8766
)
$sshArgs = @("-o", "StrictHostKeyChecking=accept-new", "-N", "-L", "${LocalPort}:127.0.0.1:8765")
if ($Key) { $sshArgs += @("-i", $Key) }
$tunnel = Start-Process ssh -ArgumentList ($sshArgs + $Server) -WindowStyle Hidden -PassThru
Start-Sleep -Seconds 3
Start-Process "http://127.0.0.1:$LocalPort"
Write-Host "Dashboard open at http://127.0.0.1:$LocalPort  (tunnel pid $($tunnel.Id); close it with: Stop-Process -Id $($tunnel.Id))"
