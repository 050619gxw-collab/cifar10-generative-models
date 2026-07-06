param(
    [string]$LogDir = "./logs/CIFAR10_LITE_V1",
    [int]$TotalSteps = 40000
)

$ErrorActionPreference = "Stop"
$ProjectRoot = Split-Path -Parent $PSScriptRoot

Push-Location (Join-Path $ProjectRoot "Unet")
try {
    python main.py `
        --flagfile=./config/CIFAR10.txt `
        --train `
        --logdir=$LogDir `
        --total_steps=$TotalSteps
}
finally {
    Pop-Location
}

