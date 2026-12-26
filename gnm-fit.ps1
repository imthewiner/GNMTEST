param(
    [Parameter(Mandatory = $true)][string]$Image,
    [string]$Out = 'C:\temp\gnm_out\fit.png',
    [ValidateSet('edge_xxs', 'vit_large')][string]$LandmarkPreset = 'edge_xxs',
    [ValidateSet('cpu', 'gpu', 'auto')][string]$RenderDevice = 'cpu'
)

# GNM single-image fit helper（CPU 渲染 llvm_ad_rgb，无需 CUDA/OptiX）
$ErrorActionPreference = 'Continue'
$Root  = 'D:\000data\002amdyData\000gitData\gnm-env'
$PyExe = Join-Path $Root 'python312\python.exe'
$Repo  = 'C:\002data\002gitdata\gnm'
$Llvm  = Join-Path $Root 'llvm-c'

if (-not (Test-Path $Image)) { throw "input image not found: $Image" }
New-Item -ItemType Directory -Force -Path (Split-Path $Out) | Out-Null

$env:HTTP_PROXY  = 'http://127.0.0.1:7890'
$env:HTTPS_PROXY = 'http://127.0.0.1:7890'
$env:NO_PROXY    = ''
$env:no_proxy    = ''
$env:HF_ENDPOINT = 'https://hf-mirror.com'
$env:GNM_CACHE_DIR = Join-Path $Root 'cache'
$env:GNM_PREDICTION_CACHE_DIR = Join-Path $Root 'cache\pred2'
$env:DRJIT_LIBLLVM_PATH = Join-Path $Llvm 'LLVM-C.dll'
if (-not ($env:PATH -split ';' -contains $Llvm)) { $env:PATH = "$Llvm;$env:PATH" }
$env:JAX_PLATFORMS = 'cpu'
$env:PYTHONUNBUFFERED = '1'

Push-Location $Repo
try {
    & $PyExe (Join-Path $Repo 'fit_gpu.py') "--input=$Image" "--output=$Out" "--landmark_preset=$LandmarkPreset" "--render_device=$RenderDevice"
    Write-Host "exit=$LASTEXITCODE"
} finally { Pop-Location }

Write-Host "done: $Out"
