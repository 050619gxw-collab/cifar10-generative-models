param(
    [switch]$Resume
)

$ErrorActionPreference = "Stop"
$ProjectRoot = Split-Path -Parent $PSScriptRoot

Push-Location (Join-Path $ProjectRoot "LLaMA")
try {
    python data/cifar10/prepare.py

    if ($Resume) {
        python train.py config/train_cifar_llama.py --init_from=resume
    }
    else {
        python train.py config/train_cifar_llama.py
    }
}
finally {
    Pop-Location
}

