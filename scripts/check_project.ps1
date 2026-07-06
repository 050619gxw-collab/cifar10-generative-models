param()

$ErrorActionPreference = "Stop"
$ProjectRoot = Split-Path -Parent $PSScriptRoot

Push-Location $ProjectRoot
try {
    python -m compileall -q Unet LLaMA
    Write-Host "compileall passed"
}
finally {
    Pop-Location
}

