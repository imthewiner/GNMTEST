# 小八上跑 GNM 的启动器：. .\gnm-env.ps1
# 用法：右键“使用 PowerShell 运行”会新开一个已配好的窗口

# 代理（Clash 7890）。注意：豆包运行时会把 huggingface.co / hf-mirror.com 写进 NO_PROXY，
# 导致 urllib 直连超时，必须清空 NO_PROXY。
$env:HTTP_PROXY  = 'http://127.0.0.1:7890'
$env:HTTPS_PROXY = 'http://127.0.0.1:7890'
$env:NO_PROXY    = ''
$env:no_proxy    = ''
$env:HF_ENDPOINT = 'https://hf-mirror.com'

$env:GNM_CACHE_DIR = 'D:\000data\002amdyData\000gitData\gnm-env\cache'
$env:GNM_PREDICTION_CACHE_DIR = 'D:\000data\002amdyData\000gitData\gnm-env\cache\pred2'

# 渲染：PyPI 的 drjit/mitsuba 不自带 LLVM-C.dll，这里用 conda-forge libllvm-c19 的 DLL
# （同目录放了它依赖的 zlib.dll / zstd.dll）。
$Global:GNM_LLVM_DIR = 'D:\000data\002amdyData\000gitData\gnm-env\llvm-c'
$env:DRJIT_LIBLLVM_PATH = "$Global:GNM_LLVM_DIR\LLVM-C.dll"
if (-not ($env:PATH -split ';' -contains $Global:GNM_LLVM_DIR)) {
    $env:PATH = "$Global:GNM_LLVM_DIR;$env:PATH"
}

# JAX 走 CPU（Windows 无 jaxlib GPU 轮子），Mitsuba 渲染用 llvm_ad_rgb（CPU）
$env:JAX_PLATFORMS = 'cpu'
$env:PYTHONUNBUFFERED = '1'

$Global:GNMPY = 'D:\000data\002amdyData\000gitData\gnm-env\python312\python.exe'
Set-Location 'C:\002data\002gitdata\gnm'

Write-Host ''
Write-Host '  GNM 环境已就绪' -ForegroundColor Green
Write-Host ('  python : ' + $Global:GNMPY)
Write-Host  '  repo   : C:\002data\002gitdata\gnm'
Write-Host  '  cache  : D:\000data\002amdyData\000gitData\gnm-env\cache (shape) / pred2 (prediction)'
Write-Host  '  render : llvm_ad_rgb (CPU) via LLVM-C.dll，cuda_ad_rgb 需 OptiX 暂不可用'
Write-Host  '  proxy  : 127.0.0.1:7890 (Clash，NO_PROXY 已清空)'
Write-Host ''
Write-Host '  常用命令：' -ForegroundColor Cyan
Write-Host '    & $GNMPY .\fit_gpu.py --landmark_preset=edge_xxs --render_device=cpu --input=<照片> --output=C:\temp\gnm_out\fit.png'
Write-Host '    .\gnm-fit.ps1 -Image <照片> -Out C:\temp\gnm_out\fit.png'
Write-Host ''
