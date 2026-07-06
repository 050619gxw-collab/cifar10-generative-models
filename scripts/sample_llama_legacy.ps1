param()

$ErrorActionPreference = "Stop"
$ProjectRoot = Split-Path -Parent $PSScriptRoot

Push-Location (Join-Path $ProjectRoot "LLaMA")
try {
    python sample_image.py
}
finally {
    Pop-Location
}

