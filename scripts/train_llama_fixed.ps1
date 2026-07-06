param(
    [switch]$Resume,
    [int]$MaxIters = 50000
)

$ErrorActionPreference = "Stop"
$ProjectRoot = Split-Path -Parent $PSScriptRoot

Push-Location (Join-Path $ProjectRoot "LLaMA")
try {
    python data/cifar10_fixed/prepare.py

    if ($Resume) {
        python train_fixed.py config/train_cifar_llama_fixed.py --init_from=resume --max_iters=$MaxIters
    }
    else {
        python train_fixed.py config/train_cifar_llama_fixed.py --max_iters=$MaxIters
    }
}
finally {
    Pop-Location
}

