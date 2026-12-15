param([ValidateSet("1","200")][string]$K="1")
$ErrorActionPreference = "Stop"
Set-Location -LiteralPath (Split-Path -Parent $PSScriptRoot)
$env:PYTHONUTF8 = "1"
$env:PYTHONNOUSERSITE = "1"
$env:UV_HTTP_TIMEOUT = "600"
$env:UV_HTTP_RETRIES = "4"
$env:UV_PYTHON_INSTALL_DIR = Join-Path $PWD.Path ".runtime\python"
$env:UV_CACHE_DIR = Join-Path $PWD.Path ".runtime\cache"
$env:UV_LINK_MODE = "hardlink"
function Invoke-BambooChecked {
    param([string]$Program, [string[]]$Parameters)
    & $Program @Parameters
    if ($LASTEXITCODE -ne 0) { throw "$Program exited with code $LASTEXITCODE" }
}
if (-not (Test-Path -LiteralPath "bundle\images.csv")) {
    throw "Missing data. Extract the complete BambooID-MDR.zip release first."
}
if (-not [Environment]::Is64BitOperatingSystem) { throw "Requires Windows x64." }
if (Get-Command nvidia-smi.exe -ErrorAction SilentlyContinue) {
    & nvidia-smi.exe --query-gpu=name,driver_version,memory.total --format=csv
}
$envRoot = Join-Path $PWD.Path ".runtime"
New-Item -Path $envRoot -ItemType Directory -Force | Out-Null
$uv = Join-Path $envRoot "uv.exe"
$python = Join-Path $envRoot "venv\Scripts\python.exe"
if (-not (Test-Path -LiteralPath $uv)) {
    Write-Host "[1/4] Downloading uv..."
    $zip = Join-Path $envRoot "uv.zip"
    Invoke-BambooChecked "curl.exe" @("-fL","--retry","4","-o",$zip,"https://github.com/astral-sh/uv/releases/download/0.8.22/uv-x86_64-pc-windows-msvc.zip")
    if ((Get-FileHash -LiteralPath $zip -Algorithm SHA256).Hash -ne "5049375aa2a5162f132b2c1cb992e25d42d47d934cab8c174dbe6f60973dcc12") {
        throw "uv checksum failed"
    }
    Expand-Archive -LiteralPath $zip -DestinationPath $envRoot -Force
}
if (-not (Test-Path -LiteralPath $python)) {
    Invoke-BambooChecked $uv @("venv","--python","3.12","--managed-python",".runtime\venv")
}
Write-Host "[2/4] Checking Python and CUDA PyTorch. First download is several GB."
$requirements = (Get-FileHash -LiteralPath "mdr4060\requirements-win.txt" -Algorithm SHA256).Hash
$stamp = Join-Path $envRoot "installed.txt"
if (-not (Test-Path -LiteralPath $stamp) -or (Get-Content -LiteralPath $stamp -Raw).Trim() -ne $requirements) {
    Invoke-BambooChecked $uv @("pip","install","--only-binary",":all:","--python",$python,"-r","mdr4060\requirements-win.txt")
    Set-Content -LiteralPath $stamp -Value $requirements -Encoding Ascii
}
Write-Host "[3/4] CUDA training K=$K. Adapter name is informational. Rerun to resume."
Invoke-BambooChecked $python @("-u","-m","mdr4060.run","--k",$K)
$result = "BambooID-MDR-K$K-results.zip"
if (-not (Test-Path -LiteralPath $result)) { throw "Missing results" }
Write-Host "[4/4] Done. Return ONLY $result"
