param(
    [switch]$EnableExperimental,
    [switch]$SkipBuild,
    [ValidateRange(1024, 65535)][int]$FrontendPort = 5173,
    [ValidateRange(1024, 65535)][int]$ApiPort = 8000
)
$ErrorActionPreference = 'Stop'
$Project = Split-Path -Parent $PSScriptRoot
$Frontend = Join-Path $Project 'frontend'
$Cache = Join-Path $Project '.cache'
[void][IO.Directory]::CreateDirectory($Cache)
$Lock = [IO.File]::Open((Join-Path $Cache 'local.lock'), 'OpenOrCreate', 'ReadWrite', 'None')
$Preview = $null
$Origin = "http://127.0.0.1:$FrontendPort"
$OriginalCors = $env:BHAASHAAI_CORS_ORIGINS
$OriginalPort = $env:BHAASHAAI_API_PORT
$OriginalBase = $env:VITE_API_BASE_URL
try {
    if ($ApiPort -eq $FrontendPort) { throw 'Choose distinct frontend and API ports.' }
    if ($SkipBuild -and $ApiPort -ne 8000) { throw 'A custom API port requires a fresh build.' }
    $env:BHAASHAAI_API_PORT = "$ApiPort"
    $env:VITE_API_BASE_URL = "http://127.0.0.1:$ApiPort/api/v1"
    if (Test-Path -LiteralPath (Join-Path $Cache 'api-control.json')) {
        throw 'An API control record exists. Run scripts/stop_backend.ps1 before starting V1.'
    }
    if (-not (Test-Path -LiteralPath (Join-Path $Frontend 'node_modules/vite'))) {
        throw 'Frontend dependencies are missing. Run npm ci in frontend first.'
    }
    if (-not $SkipBuild) {
        Push-Location -LiteralPath $Frontend
        try {
            & npm.cmd run build
            if ($LASTEXITCODE -ne 0) { throw 'Frontend build failed.' }
        } finally {
            Pop-Location
        }
    }
    if (-not (Test-Path -LiteralPath (Join-Path $Frontend 'dist/index.html'))) {
        throw 'Build the frontend before using -SkipBuild.'
    }
    $Info = New-Object Diagnostics.ProcessStartInfo
    $Info.FileName = (Get-Command node.exe -CommandType Application | Select-Object -First 1).Source
    $Info.Arguments = "scripts/local-preview.mjs $FrontendPort"
    $Info.WorkingDirectory = $Frontend
    $Info.UseShellExecute = $false
    $Info.CreateNoWindow = $true
    $Info.RedirectStandardInput = $true
    $Preview = [Diagnostics.Process]::Start($Info)
    $Ready = $false
    for ($i = 0; $i -lt 60; $i++) {
        if ($Preview.HasExited) { throw 'Frontend exited. Check that port 5173 is available.' }
        try {
            $Response = Invoke-WebRequest -Uri "$Origin/" -UseBasicParsing -TimeoutSec 2
            if ($Response.StatusCode -eq 200 -and $Response.Content -match '<title>BhashaAI') {
                $Ready = $true
                break
            }
        } catch {
            Start-Sleep -Milliseconds 250
        }
    }
    if (-not $Ready -or $Preview.HasExited) { throw 'The local frontend failed its startup check.' }
    $env:BHAASHAAI_CORS_ORIGINS = $Origin
    Write-Output "BhashaAI V1 research workspace $Origin/"
    Write-Output 'Keep this terminal open. Run scripts/stop_local.ps1 in another terminal to stop.'
    & (Join-Path $PSScriptRoot 'start_backend.ps1') -EnableExperimental:$EnableExperimental -DisableExperimental:(-not $EnableExperimental)
    if ($LASTEXITCODE -ne 0) { throw 'The local API exited with an error.' }
} finally {
    try {
        if ($Preview) {
            $Preview.StandardInput.Close()
            if (-not $Preview.WaitForExit(5000)) {
                $Preview.Kill()
                $Preview.WaitForExit()
            }
            $Preview.Dispose()
        }
    } finally {
        $env:BHAASHAAI_CORS_ORIGINS = $OriginalCors
        $env:BHAASHAAI_API_PORT = $OriginalPort
        $env:VITE_API_BASE_URL = $OriginalBase
        $Lock.Dispose()
    }
}
