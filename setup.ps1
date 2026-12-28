# Sets up make3d on Windows with an NVIDIA graphics card. Safe to run again; it resumes. Start it with setup.cmd.
#   setup.cmd          everything (about 27 GB of models)
#   setup.cmd -Code    engines and packages only, no models
param([switch]$Code)
$ErrorActionPreference = "Stop"
$env:PYTHONUTF8 = "1"
Set-Location $PSScriptRoot

function Run {  # stop when a program fails; PowerShell does not do that by itself
    $program, $rest = $args
    & $program @rest
    if ($LASTEXITCODE -ne 0) { throw "$program failed (code $LASTEXITCODE). Run setup.cmd again to continue." }
}

function Need($name, $winget) {
    if (Get-Command $name -ErrorAction SilentlyContinue) { return }
    if ((Read-Host "$name is missing. Install it with winget? (y/n)") -ne "y") { throw "Setup needs $name." }
    Run winget install --id $winget -e --accept-source-agreements --accept-package-agreements
    $env:Path = [Environment]::GetEnvironmentVariable("Path", "Machine") + ";" + [Environment]::GetEnvironmentVariable("Path", "User")
    if (-not (Get-Command $name -ErrorAction SilentlyContinue)) { throw "$name is installed. Close this window and run setup.cmd again." }
}
Need git Git.Git
Need uv astral-sh.uv

if (Get-Command nvidia-smi -ErrorAction SilentlyContinue) {
    Write-Host "Graphics card: $(nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader)"
} else {
    Write-Warning "No NVIDIA graphics card or driver found. make3d needs one on Windows."
}

function Engine($folder, $url, $commit) {  # the commit make3d was tested with
    if (-not (Test-Path "$folder\.git")) { Run git clone --filter=blob:none --no-checkout $url $folder }
    Run git -C $folder -c core.longpaths=true checkout --quiet --detach $commit
}
Engine engine https://github.com/dgrauet/Hunyuan3D-2.1-mlx.git 496afdaf952511895a0a5afcc92114eb53621ae9
Engine detail https://github.com/dgrauet/Direct3D-V3-mlx.git 25e9b4ca2349309becf5ddd1a5a7234ccddcced5

if (-not (Test-Path .venv\Scripts\python.exe)) { Run uv venv --python 3.12 .venv }
Run uv pip install --python .venv\Scripts\python.exe -r requirements.txt
if (-not (Test-Path detail\.venv\Scripts\python.exe)) { Run uv venv --python 3.12 detail\.venv }
Run uv pip install --python detail\.venv\Scripts\python.exe -r requirements-detail.txt

$python = Join-Path $PSScriptRoot ".venv\Scripts\python.exe"
$blender = & $python -c "from places import blender; print(blender() or '')"
if (-not $blender) {
    Write-Warning "Blender was not found. Get it from https://www.blender.org/download/ or run: winget install BlenderFoundation.Blender"
}

if (-not $Code) {
    Write-Host "`nBackground remover (0.2 GB)"
    Run $python -u download.py --cutout
    Write-Host "`nHunyuan3D 2.1 (15 GB)"
    Run $python -u download.py
    Write-Host "`nDirect3D-V3 (8.5 GB)"
    Run $python -u download.py --detail
    if (-not (Test-Path weights\dinov3-vith16plus\model.safetensors)) {
        Write-Host "`nDINOv3 (3 GB) needs Meta's approval, once:"
        Write-Host "  1. Accept the licence at https://huggingface.co/facebook/dinov3-vith16plus-pretrain-lvd1689m"
        Write-Host "  2. In another window: $(Join-Path $PSScriptRoot '.venv\Scripts\hf.exe') auth login"
        Write-Host "This waits and carries on by itself. Ctrl-C is fine too: without DINOv3, make3d skips the fine detail step."
        Run $python -u wait_dinov3.py
    }
}
Write-Host "`nReady. Drag a picture onto make3d.cmd, or double-click it to choose one."
