param(
    [string]$OutDir = "out-cifar-llama-fixed",
    [int]$TotalSamples = 64
)

$ErrorActionPreference = "Stop"
$ProjectRoot = Split-Path -Parent $PSScriptRoot

Push-Location (Join-Path $ProjectRoot "LLaMA")
try {
    python sample_image_fixed.py --out_dir $OutDir --total_samples $TotalSamples
}
finally {
    Pop-Location
}

