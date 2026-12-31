param(
    [ValidateRange(1, 600)][int]$WaitSeconds = 60
)
$ErrorActionPreference = 'Stop'
$Project = Split-Path -Parent $PSScriptRoot
$LockPath = Join-Path $Project '.cache/local.lock'
& (Join-Path $PSScriptRoot 'stop_backend.ps1') -WaitSeconds $WaitSeconds
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
for ($i = 0; $i -lt 30; $i++) {
    if (-not (Test-Path -LiteralPath $LockPath)) { break }
    try {
        $Lock = [IO.File]::Open($LockPath, 'Open', 'ReadWrite', 'None')
        $Lock.Dispose()
        break
    } catch [IO.IOException] {
        Start-Sleep -Milliseconds 250
    }
}
if ($i -eq 30) { throw 'The local launcher is still active. Check its terminal.' }
Write-Output 'Local launcher stopped.'
