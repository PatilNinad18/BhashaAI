param(
    [ValidateRange(1, 65535)][int]$Port = 8000,
    [ValidateRange(1, 600)][int]$WaitSeconds = 60
)
$ErrorActionPreference = 'Stop'
$Project = Split-Path -Parent $PSScriptRoot
$Cache = Join-Path $Project '.cache'
$Control = Join-Path $Cache 'api-control.json'
if (-not (Test-Path -LiteralPath $Control)) {
    $Listener = Get-NetTCPConnection -LocalPort $Port -State Listen -ErrorAction SilentlyContinue
    if ($Listener) {
        Write-Warning "Port $Port has a listener without a managed API control record. Close the corresponding server terminal before restarting."
        exit 1
    }
    Write-Output 'The managed API is not running.'
    exit 0
}
$State = Get-Content -LiteralPath $Control -Raw | ConvertFrom-Json
if ($State.token -notmatch '^[0-9a-f]{32}$' -or $State.pid -le 0) {
    throw 'Invalid API control file. Verify the server state before changing the file.'
}
$Process = Get-Process -Id $State.pid -ErrorAction SilentlyContinue
if (-not $Process) {
    $RecordedPort = if ($State.port) { $State.port } else { $Port }
    $Listener = Get-NetTCPConnection -LocalPort $RecordedPort -State Listen -ErrorAction SilentlyContinue
    if ($Listener) {
        Write-Warning "The recorded process is unavailable, but port $RecordedPort still has a listener. Verify the server terminal before restarting."
        exit 1
    }
    # Do not remove a control record created by a new instance after this read.
    if ((Get-Content -LiteralPath $Control -Raw | ConvertFrom-Json).token -eq $State.token) {
        Write-Output 'The recorded API process has exited. Removing stale control state.'
        Remove-Item -LiteralPath $Control
    }
    exit 0
}
$Stop = Join-Path $Cache ('api-stop-' + $State.token)
Set-Content -LiteralPath $Stop -Value 'stop' -Encoding ASCII
Write-Output 'Graceful shutdown requested. Running jobs will be cancelled and workers reaped.'
for ($i = 0; $i -lt ($WaitSeconds * 2); $i++) {
    if (-not (Test-Path -LiteralPath $Control)) {
        Write-Output 'API stopped.'
        exit 0
    }
    Start-Sleep -Milliseconds 500
}
Write-Warning 'Shutdown is still in progress. Wait for the startup terminal to exit before restarting.'
exit 1
