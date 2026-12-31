param(
    [switch]$EnableExperimental,
    [switch]$DisableExperimental
)
$ErrorActionPreference = 'Stop'
if ($EnableExperimental -and $DisableExperimental) {
    throw 'Choose only one experimental mode startup switch.'
}
$PreviousExperimental = $env:BHAASHAAI_ENABLE_EXPERIMENTAL
if ($EnableExperimental) { $env:BHAASHAAI_ENABLE_EXPERIMENTAL = 'true' }
if ($DisableExperimental) { $env:BHAASHAAI_ENABLE_EXPERIMENTAL = 'false' }
$Project = Split-Path -Parent $PSScriptRoot
Push-Location -LiteralPath $Project
try {
    $env:PYTHONPATH = Join-Path $Project 'src'
    if ($env:BHAASHAAI_API_PYTHON) {
        & $env:BHAASHAAI_API_PYTHON -m bhashaai.api
    } else {
        # Existing CPU API packages are installed in Python 3.13. Model workers use their own venvs.
        & py -3.13 -m bhashaai.api
    }
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
} finally {
    Pop-Location
    if ($EnableExperimental -or $DisableExperimental) {
        $env:BHAASHAAI_ENABLE_EXPERIMENTAL = $PreviousExperimental
    }
}
