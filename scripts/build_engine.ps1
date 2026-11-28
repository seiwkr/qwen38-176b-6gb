# build_engine.ps1 - Clone/patch/build the 6GB-optimized Strata engine and install it into sync_strata_lab\engine_patched\bin.
# Called by build_engine.bat. ASCII-only for Windows PowerShell 5.1 and PowerShell 7 compatibility.
param(
    [string]$CudaArch = '',
    [string]$CudaRoot = '',
    [switch]$Reconfigure,
    [switch]$CheckOnly
)

Set-StrictMode -Version Latest
$ErrorActionPreference = 'Stop'

$Root = Split-Path $PSScriptRoot -Parent
$EngineSrc = Join-Path $Root 'engine_src'
$PatchFile = Join-Path $Root 'patches\sync_xs_lab_engine.patch'
$OutDir = Join-Path $Root 'sync_strata_lab\engine_patched\bin'
$OutExe = Join-Path $OutDir 'strata.exe'
$BaseRepo = 'https://github.com/hiruhiru2005/sync-strata-engine.git'
$BaseCommit = '824dc0a'

function Find-VcVars64 {
    $vswhere = Join-Path ${env:ProgramFiles(x86)} 'Microsoft Visual Studio\Installer\vswhere.exe'
    if (Test-Path -LiteralPath $vswhere) {
        $installPath = & $vswhere -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath 2>$null
        if ($installPath) {
            $vc = Join-Path $installPath 'VC\Auxiliary\Build\vcvars64.bat'
            if (Test-Path -LiteralPath $vc) { return $vc }
        }
    }
    foreach ($year in @('2022', '2026')) {
        foreach ($edition in @('BuildTools', 'Community', 'Professional', 'Enterprise')) {
            $vc = "C:\Program Files\Microsoft Visual Studio\$year\$edition\VC\Auxiliary\Build\vcvars64.bat"
            if (Test-Path -LiteralPath $vc) { return $vc }
            $vc86 = "C:\Program Files (x86)\Microsoft Visual Studio\$year\$edition\VC\Auxiliary\Build\vcvars64.bat"
            if (Test-Path -LiteralPath $vc86) { return $vc86 }
        }
    }
    return $null
}

function Find-Cuda13Root {
    param([string]$Requested)
    if ($Requested) {
        if (Test-Path -LiteralPath (Join-Path $Requested 'bin\nvcc.exe')) { return $Requested }
        throw "nvcc.exe not found under specified CudaRoot: $Requested"
    }
    foreach ($cand in @($env:CUDAToolkit_ROOT, $env:CUDA_PATH)) {
        if ($cand -and ($cand -match 'v13\.') -and (Test-Path -LiteralPath (Join-Path $cand 'bin\nvcc.exe'))) {
            return $cand
        }
    }
    $cudaBase = 'C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA'
    if (Test-Path -LiteralPath $cudaBase) {
        $dirs = @(Get-ChildItem -LiteralPath $cudaBase -Directory -Filter 'v13.*' | Sort-Object Name -Descending)
        foreach ($d in $dirs) {
            if (Test-Path -LiteralPath (Join-Path $d.FullName 'bin\nvcc.exe')) { return $d.FullName }
        }
    }
    return $null
}

function Detect-CudaArch {
    param([string]$Requested)
    if ($Requested) { return ($Requested -replace '\.', '') }
    $smi = Get-Command nvidia-smi -ErrorAction SilentlyContinue
    if ($smi) {
        $cap = (& nvidia-smi --query-gpu=compute_cap --format=csv,noheader 2>$null | Select-Object -First 1)
        if ($cap) {
            $clean = ($cap.Trim() -replace '\.', '')
            if ($clean -match '^\d{2,3}$') { return $clean }
        }
    }
    Write-Host '[!] Could not auto-detect GPU compute capability via nvidia-smi; defaulting to 86 (RTX 3060).' -ForegroundColor Yellow
    return '86'
}

if (-not (Get-Command git -ErrorAction SilentlyContinue)) {
    throw 'git is not on PATH. Install Git for Windows first.'
}
if (-not (Test-Path -LiteralPath $PatchFile)) {
    throw "Patch file not found: $PatchFile"
}

$vcVars = Find-VcVars64
if (-not $vcVars) {
    throw 'Visual Studio 2022 C++ Build Tools (vcvars64.bat) not found. Install Visual Studio 2022 Build Tools with "Desktop development with C++".'
}

$cuda = Find-Cuda13Root -Requested $CudaRoot
if (-not $cuda) {
    throw 'CUDA Toolkit 13.x not found. Install CUDA 13.0+ or set CUDAToolkit_ROOT.'
}
$nvcc = Join-Path $cuda 'bin\nvcc.exe'
$arch = Detect-CudaArch -Requested $CudaArch

Write-Host "VS vcvars64 : $vcVars"
Write-Host "CUDA 13     : $cuda"
Write-Host "CUDA Arch   : sm_$arch"
Write-Host "Engine src  : $EngineSrc"
Write-Host "Patch file  : $PatchFile"

if ($CheckOnly) {
    Write-Host 'Prerequisite check passed.' -ForegroundColor Green
    exit 0
}

if (-not (Test-Path -LiteralPath $EngineSrc)) {
    Write-Host "[1/4] Cloning $BaseRepo into engine_src..." -ForegroundColor Cyan
    & git clone $BaseRepo $EngineSrc
    if ($LASTEXITCODE -ne 0) { throw "git clone failed (exit $LASTEXITCODE)" }
    & git -C $EngineSrc checkout $BaseCommit
    if ($LASTEXITCODE -ne 0) { throw "git checkout $BaseCommit failed (exit $LASTEXITCODE)" }
    Write-Host '[2/4] Applying 6GB VRAM optimization patch...' -ForegroundColor Cyan
    & git -C $EngineSrc apply --whitespace=nowarn $PatchFile
    if ($LASTEXITCODE -ne 0) { throw "git apply failed (exit $LASTEXITCODE)" }
} else {
    $mtpHeader = Join-Path $EngineSrc 'include\strata\core\mtp.hpp'
    $alreadyPatched = (Test-Path -LiteralPath $mtpHeader) -and (Select-String -LiteralPath $mtpHeader -Pattern 'experts_host_' -Quiet)
    if ($alreadyPatched) {
        Write-Host '[1/4] engine_src already exists and is patched; skipping clone/apply.' -ForegroundColor Cyan
    } else {
        Write-Host '[2/4] Applying 6GB VRAM optimization patch to existing engine_src...' -ForegroundColor Cyan
        & git -C $EngineSrc apply --whitespace=nowarn $PatchFile
        if ($LASTEXITCODE -ne 0) { throw "git apply failed (exit $LASTEXITCODE). Check engine_src is at commit $BaseCommit." }
    }
}

$buildNinja = Join-Path $EngineSrc 'build-cu13\build.ninja'
$needConfigure = $Reconfigure -or (-not (Test-Path -LiteralPath $buildNinja))
$nvccCmake = $nvcc -replace '\\', '/'

$cmdParts = @("call `"$vcVars`"", "cd /d `"$EngineSrc`"", "set `"CUDAToolkit_ROOT=$cuda`"")
if ($needConfigure) {
    Write-Host "[3/4] Configuring CMake (Ninja, Release, sm_$arch)..." -ForegroundColor Cyan
    $cmdParts += "cmake -B build-cu13 -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_COMPILER=`"$nvccCmake`" -DCMAKE_CUDA_ARCHITECTURES=$arch"
}
Write-Host '[3/4] Building strata.exe...' -ForegroundColor Cyan
$cmdParts += 'cmake --build build-cu13 --target strata'

$fullCmd = $cmdParts -join ' && '
& cmd.exe /d /c $fullCmd
if ($LASTEXITCODE -ne 0) {
    throw "Engine build failed (exit $LASTEXITCODE)"
}

$builtExe = Join-Path $EngineSrc 'build-cu13\strata.exe'
if (-not (Test-Path -LiteralPath $builtExe)) {
    throw "Build finished but strata.exe not found at $builtExe"
}

Write-Host "[4/4] Installing strata.exe -> $OutExe" -ForegroundColor Cyan
New-Item -ItemType Directory -Force -Path $OutDir | Out-Null
Copy-Item -LiteralPath $builtExe -Destination $OutExe -Force

Write-Host ''
Write-Host "Done! Patched engine installed: $OutExe" -ForegroundColor Green
Write-Host 'Run start.bat (or start.bat 256k / start.bat coder) to launch with the patched engine.'
exit 0
