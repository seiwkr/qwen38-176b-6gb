# start_sync_xs_fast.ps1 - the fast configuration of the local Sync-XS server (RESEARCH_NOTE.md section 9).
#   patched engine (sync_strata_lab\engine_patched, source: engine_src + patches\sync_xs_lab_engine.patch)
#   + MTP drafter with its 512 experts in host memory (STRATA_MTP_EXPERTS_HOST=1)
#   + tail skip R4, draft positions skip from rank SpecRank (STRATA_ROUTE_TAIL_SKIP_SPEC), --spec-min-p MinP
#   + prompt-lookup windows up to LookupMaxT tokens, chained after the MTP's drafts (copy-heavy edits: ~100 tok/s)
# ASCII only. Runs in the foreground (start_server.ps1 / start.bat starts it hidden).
param(
    [ValidateRange(0, 9)]
    [int]$TailSkip = 4,
    [ValidateRange(0, 9)]
    [int]$SpecRank = 3,
    [double]$MinP = 0.7,
    [ValidateRange(0, 16)]
    [int]$LookupMaxT = 0,
    [ValidateRange(-1, 8)]
    [int]$LookupChain = -1,
    [ValidateSet(8192, 16384, 32768, 65536, 131072, 262144)]
    [int]$MaxContext = 65536,
    [ValidateSet('q4_0', 'k8v4', 'int8')]
    [string]$KvFormat = 'k8v4',
    [int]$Port = 8080,
    [int]$ResidentBudgetGiB = 0,
    [switch]$SkipRamSqueeze,
    [string]$Profile = '',
    [switch]$LearnProfile,
    [string]$DumpRouting = '',
    [string]$PleIo = '',   # --ple-io direct|mmap (default: the engine's; env PLE_IO also works)
    [int]$ExpertCache = 48,
    [int]$VramReserveMiB = 512,
    [switch]$FastPrefill,  # 217-311 tok/s layer-major prefill (incl. 256K with Dense Q4_K + HC Q4): --prefill-head-alias + LM_R=host + LM_MARGIN_MIB=16
    [switch]$NoDenseQ4K,
    [switch]$NoHcQ4,
    [switch]$RouterQ8,     # opt-in: quantize 72 router/indexer BF16 matrices to Q8_0 (-73.8 MiB VRAM, net -66.3 MiB)
    [switch]$NoVision,
    [switch]$NoSpec,
    [switch]$NoEosGuard,
    [switch]$NoEosBias,
    [switch]$Uncensored,
    [ValidateSet('', 'none', 'low', 'medium', 'high')]
    [string]$Thinking = ''
)
if (-not $PleIo -and $env:PLE_IO) { $PleIo = $env:PLE_IO }
if (-not $FastPrefill -and $env:FASTPREFILL -eq '1') { $FastPrefill = $true }
if (-not $Thinking -and $env:STRATA_THINKING) { $Thinking = $env:STRATA_THINKING.ToLowerInvariant() }

# Auto-detect GPU VRAM and System RAM so 6GB/32GB as well as 8GB-24GB+ VRAM / 16GB-64GB+ RAM PCs work out of the box.
$TotalRamGiB = 32
try {
    $cs = Get-CimInstance Win32_ComputerSystem -ErrorAction Stop
    if ($cs.TotalPhysicalMemory -gt 0) { $TotalRamGiB = [int][math]::Round($cs.TotalPhysicalMemory / 1GB) }
} catch {}
$TotalVramMiB = 6144
try {
    $vraw = (& nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits 2>$null | Select-Object -First 1)
    if ($vraw -and ($vraw.Trim() -match '^\d+$')) { $TotalVramMiB = [int]$vraw.Trim() }
} catch {}

$MtpExpertsHost = ($TotalVramMiB -lt 16384)
$KvResident = if ($TotalVramMiB -ge 16384) {
    0
} elseif ($TotalVramMiB -ge 12288) {
    if ($MaxContext -ge 131072) { 20480 } else { 0 }
} else {
    if ($MaxContext -ge 65536) { 20480 } else { 0 }
}
# 6GB VRAM lookup tiers: 64K uses full 16/8; 128K uses balanced 8/4 (~45 MiB, keeps copy/code lookup active);
# 256K caps at 4/0 so layer-major 2048t super-chunk prefill keeps VRAM headroom on 2nd+ turns.
if ($LookupMaxT -le 0) {
    $LookupMaxT = if ($TotalVramMiB -lt 7680 -and $MaxContext -ge 262144) { 4 }
                  elseif ($TotalVramMiB -lt 7680 -and $MaxContext -ge 131072) { 8 }
                  else { 16 }
}
if ($LookupChain -lt 0) {
    $LookupChain = if ($TotalVramMiB -lt 7680 -and $MaxContext -ge 262144) { 0 }
                   elseif ($TotalVramMiB -lt 7680 -and $MaxContext -ge 131072) { 4 }
                   else { 8 }
}
$ConvCacheMiB = if ($TotalRamGiB -ge 48) { 2048 } else { 1024 }

$ErrorActionPreference = "Stop"
$Root = Split-Path $PSScriptRoot -Parent
$Lab = Join-Path $Root "sync_strata_lab"
$ServeRoot = Join-Path $Lab "engine\serve"
$CfgPath = Join-Path $Lab "sync_xs_fast_serve_config.json"
$FastExe = Join-Path $Lab "engine_patched\bin\strata.exe"
$UsePatched = Test-Path -LiteralPath $FastExe
if (-not $UsePatched) {
    Write-Host "[!] Patched engine not found ($FastExe); falling back to upstream engine (no MTP host offload)." -ForegroundColor Yellow
}

if (-not $SkipRamSqueeze) {
    Write-Host "[1/2] Running gentle RAM Squeeze (trim idle working sets)..." -ForegroundColor Cyan
    python -c "import sys; sys.path.insert(0, r'$Lab\launcher'); import ramsqueeze; r = ramsqueeze.run(mode='trim'); print('RAM squeeze: freed %.1f GiB (free RAM %.1f -> %.1f GiB, %.1fs)' % (r.get('freed_gib', 0), r.get('before_gib', 0), r.get('after_gib', 0), r.get('seconds', 0)))"
}

# Measure live free RAM AFTER RAM Squeeze so ResidentBudgetGiB leaves enough dynamic headroom to prevent swap thrashing.
$FreeRamGiB = 20
try {
    $os = Get-CimInstance Win32_OperatingSystem -ErrorAction Stop
    if ($os.FreePhysicalMemory -gt 0) { $FreeRamGiB = [int][math]::Floor($os.FreePhysicalMemory / 1MB) }
} catch {}
if ($ResidentBudgetGiB -le 0) {
    $kvPinGiB = if ($KvResident -gt 0) { if ($MaxContext -ge 262144) { 2 } elseif ($MaxContext -ge 131072) { 1 } else { 0 } } else { 0 }
    $mtpPinGiB = if ($MtpExpertsHost) { 1 } else { 0 }
    $autoBudget = [int][math]::Floor($TotalRamGiB * 0.35) - 1 - $mtpPinGiB - $kvPinGiB
    $ramMargin = [math]::Max(12, [int][math]::Floor($TotalRamGiB * 0.35))
    $freeCap = $FreeRamGiB - $ramMargin - $kvPinGiB - $mtpPinGiB
    $ResidentBudgetGiB = [math]::Max(4, [math]::Min(21, [math]::Min($autoBudget, $freeCap)))
}

$DenseQ4kDir = Join-Path $Lab "dense_nq_q4k"
$DenseQ4kIdx = Join-Path $DenseQ4kDir "dense_nq.txt"
$BuildDensePy = Join-Path $Root "scripts\build_dense_q4k_bf16.py"
if (-not $NoDenseQ4K -and -not (Test-Path -LiteralPath $DenseQ4kIdx) -and (Test-Path -LiteralPath $BuildDensePy)) {
    Write-Host "[setup] First run: building Dense Q4_K pack (-247.5 MiB VRAM, ~30s)..." -ForegroundColor Cyan
    try {
        python -X utf8 $BuildDensePy
    } catch {
        Write-Host "[!] Dense Q4_K auto-build skipped (install numpy/torch to enable): $_" -ForegroundColor Yellow
    }
}

$EosGuardBin = Join-Path $Lab "engine\data\eos_guard.bin"
$MakeEosPy = Join-Path $Root "scripts\make_eos_guard.py"
if (-not $NoEosGuard -and -not (Test-Path -LiteralPath $EosGuardBin) -and (Test-Path -LiteralPath $MakeEosPy)) {
    Write-Host "[setup] First run: generating eos_guard.bin..." -ForegroundColor Cyan
    try {
        python -X utf8 $MakeEosPy
    } catch {
        Write-Host "[!] eos_guard.bin auto-build skipped: $_" -ForegroundColor Yellow
    }
}

$DryBreakersBin = Join-Path $Lab "engine\data\dry_breakers.bin"
$MakeDryPy = Join-Path $Root "scripts\make_dry_breakers.py"
if (-not (Test-Path -LiteralPath $DryBreakersBin) -and (Test-Path -LiteralPath $MakeDryPy)) {
    Write-Host "[setup] First run: generating dry_breakers.bin..." -ForegroundColor Cyan
    try {
        python -X utf8 $MakeDryPy
    } catch {
        Write-Host "[!] dry_breakers.bin auto-build skipped: $_" -ForegroundColor Yellow
    }
}

$PatchServePy = Join-Path $Root "scripts\patch_serve.py"
if (Test-Path -LiteralPath $PatchServePy) {
    try {
        python -X utf8 $PatchServePy
    } catch {
        Write-Host "[!] patch_serve.py skipped: $_" -ForegroundColor Yellow
    }
}

$HuihuiCvec = Join-Path $Lab "engine\data\Huihui-Qwen3.8-Flash-Next-refusal-direction-r.gguf"
if ($Uncensored -and -not (Test-Path -LiteralPath $HuihuiCvec)) {
    Write-Host "[setup] Downloading low-KL refusal vector (Huihui-Qwen3.8-Flash-Next-refusal-direction-r.gguf, 480 KB)..." -ForegroundColor Cyan
    try {
        $cvecDir = Split-Path $HuihuiCvec -Parent
        if (-not (Test-Path -LiteralPath $cvecDir)) { New-Item -ItemType Directory -Path $cvecDir -Force | Out-Null }
        $cvecUrl = "https://huggingface.co/alesha-pro/Qwen3.8-Flash-Next-abliterated-GSQ-RCO-Strata-GGUF/resolve/main/Huihui-Qwen3.8-Flash-Next-refusal-direction-r.gguf"
        Invoke-WebRequest -Uri $cvecUrl -OutFile $HuihuiCvec -UseBasicParsing -TimeoutSec 30
    } catch {
        if (Test-Path -LiteralPath $HuihuiCvec) { Remove-Item -LiteralPath $HuihuiCvec -Force -ErrorAction SilentlyContinue }
        Write-Host "[!] Huihui cvec download skipped (falling back to bundled vector): $_" -ForegroundColor Yellow
    }
}
$ConsensusCvec = Join-Path $Lab "engine\data\Qwen3.8-Flash-Next-consensus-and-cvec.gguf"
$MakeConsensusPy = Join-Path $Root "scripts\make_consensus_cvec.py"
if ($Uncensored -and (Test-Path -LiteralPath $HuihuiCvec) -and -not (Test-Path -LiteralPath $ConsensusCvec) -and (Test-Path -LiteralPath $MakeConsensusPy)) {
    Write-Host "[setup] Synthesizing consensus (AND) refusal vector..." -ForegroundColor Cyan
    try {
        python -X utf8 $MakeConsensusPy
    } catch {
        Write-Host "[!] Consensus cvec synthesis skipped (using Huihui vector directly): $_" -ForegroundColor Yellow
    }
}

$MinPText = [string]::Format([cultureinfo]::InvariantCulture, '{0}', $MinP)
Write-Host "[2/2] Hardware: VRAM ${TotalVramMiB} MiB, RAM ${TotalRamGiB} GiB -> ResidentBudget ${ResidentBudgetGiB} GiB, LookupMaxT $LookupMaxT, LookupChain $LookupChain, KvResident $KvResident, MtpHost=$MtpExpertsHost" -ForegroundColor DarkCyan
Write-Host "[2/2] Fast config: R$TailSkip, draft positions from rank $SpecRank, spec-min-p $MinPText, ctx $MaxContext, port $Port" -ForegroundColor Cyan
python -c @"
import sys, json
sys.path.insert(0, r'$Root\scripts')
from bench_sync_xs_6gb import build_config, CVEC_PATH
use_patched = ('$UsePatched' == 'True')
mtp_host = ('$MtpExpertsHost' == 'True')
extra_env = {}
if use_patched:
    extra_env['STRATA_ROUTE_TAIL_SKIP_SPEC'] = '$SpecRank'
    if mtp_host:
        extra_env['STRATA_MTP_EXPERTS_HOST'] = '1'
cfg_path, log_path = build_config(
    port=$Port, use_mtp=use_patched, dflash2_pack='', expert_cache='$ExpertCache', vram_reserve_mib=$VramReserveMiB,
    max_context=$MaxContext, kv_format='$KvFormat', prefill_chunk='256', suffix_draft=2,
    resident_budget_gib=$ResidentBudgetGiB, pool_cores='', tail_skip_default=$TailSkip,
    buffered_file_tier=True, no_hc_q8=False,
    extra_env=extra_env,
    kv_resident=$KvResident, uncensored=('$Uncensored' == 'True'),
    conversation_cache_mib=$ConvCacheMiB,
)
import os
if '$Uncensored' == 'True':
    if CVEC_PATH.exists():
        print('Uncensored (refusal_reduction) ON:', CVEC_PATH)
    else:
        print('[!] Uncensored requested, but cvec not found:', CVEC_PATH)
cfg = json.load(open(cfg_path, encoding='utf-8'))
if '$Uncensored' == 'True' and not os.environ.get('STRATA_CVEC_MAX_GEN'):
    cfg['env']['STRATA_CVEC_MAX_GEN'] = '0'
    print('Uncensored full-gen mode: STRATA_CVEC_MAX_GEN=0 (low-KL Huihui-r 1..47 always ON)')
if use_patched:
    cfg['exe'] = r'$FastExe'
    cfg['lib_dirs'] = [r'$Lab\engine_patched\bin', r'$Lab\engine\bin']
cfg['reasoning_effort'] = 'medium'
cfg['reasoning_budget_tokens'] = 2048
cfg['reasoning_loop_recovery'] = 'stop'
if '$Thinking':
    cfg['reasoning_effort'] = '$Thinking'
    print('Thinking default (reasoning_effort):', '$Thinking')
dense_q4k = os.environ.get('STRATA_QL_DENSE_NQ') or r'$Lab\dense_nq_q4k'
has_dense_q4k = os.path.exists(os.path.join(dense_q4k, 'dense_nq.txt')) and '$NoDenseQ4K' != 'True'
if has_dense_q4k:
    cfg['env']['STRATA_QL_DENSE_NQ'] = dense_q4k
    a0 = cfg['args']
    if '--expert-cache' in a0: a0[a0.index('--expert-cache') + 1] = 'auto'
    print('Dense Q4_K ON (-247.5 MiB VRAM, auto expert-cache):', dense_q4k)
has_hc_q4 = use_patched and '$NoHcQ4' != 'True'
if has_hc_q4:
    cfg['env']['STRATA_HC_Q4'] = '1'
    print('HC Q4_0-split ON (-300.0 MiB VRAM)')
if use_patched and '$RouterQ8' == 'True':
    cfg['env']['STRATA_ROUTER_Q8'] = '1'
    print('Router/Indexer Q8_0 ON (-73.8 MiB VRAM, net -66.3 MiB)')
vis_exe = r'$Lab\engine\bin\strata-vision.exe'
vis_mmproj = r'$Lab\models\sync-shared\vision\mmproj-F16.gguf'
vis_model = r'$Lab\models\sync-shared\native-gguf\Qwen3.8-Flash-Next-Sync-common.gguf'
if '$NoVision' != 'True' and os.path.exists(vis_exe) and os.path.exists(vis_mmproj) and os.path.exists(vis_model):
    cfg['vision'] = {
        'exe': vis_exe,
        'mmproj': vis_mmproj,
        'model': vis_model,
        'gpu': False,
        'max_tokens': 576,
        'threads': 8,
        'elastic': True,
        'elastic_idle_s': 120,
    }
    if '--vision' not in cfg['args']:
        cfg['args'].append('--vision')
    print('Vision ON (CPU strata-vision, ~0 MiB VRAM):', vis_mmproj)
if '$FastPrefill' == 'True' and ($MaxContext <= 65536 or (has_dense_q4k and has_hc_q4)):
    a0 = cfg['args']
    if '--expert-cache' in a0: a0[a0.index('--expert-cache') + 1] = 'auto'
    for fl in ('--prefill-head-alias', '--short-read', '0'):
        if fl not in a0: a0.append(fl)
    cfg['env']['STRATA_PREFILL_LAYER_MAJOR'] = '1'
    cfg['env']['STRATA_PREFILL_LM_R'] = 'host'
    cfg['env']['STRATA_PREFILL_LM_MARGIN_MIB'] = '16'
    cfg['env']['STRATA_PREFILL_LM_TOKENS'] = '2048'
    print('FastPrefill ON: layer-major super-chunk 2048t (217-311 tok/s)')
if $KvResident > 0:
    if '--kv-grow' in cfg['args']: cfg['args'].remove('--kv-grow')
    print('KV streaming ON: --kv-resident $KvResident (VRAM KV capped at ~0.15 GiB)')
guard = r'$Lab\engine\data\eos_guard.bin'
if os.path.exists(guard) and '$NoEosGuard' != 'True':
    cfg['env']['STRATA_EOS_GUARD'] = guard
    print('EOS guard:', guard)
a = cfg['args']
if '--spec-min-p' in a: a[a.index('--spec-min-p') + 1] = '$MinPText'
if '--lookup-max-t' in a: a[a.index('--lookup-max-t') + 1] = '$LookupMaxT'
prof = r'$Profile'
import os
default_prof = r'$Lab\engine\data\expert-profile-workload.bin'
if not prof and os.path.exists(default_prof):
    prof = default_prof
if prof:
    a[a.index('--expert-profile') + 1] = prof
    print('Expert profile:', prof)
if '$LearnProfile' == 'True':
    a += ['--expert-profile-save', r'$Lab\engine\data\expert-profile-learned.bin', '--expert-profile-save-every', '1']
if '$NoSpec' == 'True':      # diagnosis: no speculation of any kind (research note 9-5)
    for flag in ('--mtp', '--mtp-max-t', '--spec-min-p', '--lookup-max-t', '--suffix-draft', '--lookup-chain'):
        if flag in a:
            i = a.index(flag); del a[i:i + 2]
    a[a.index('--spec') + 1] = '2'      # a native pack needs --spec >= 2: windows of 2, no drafter
    print('NoSpec args:', ' '.join(a[-6:]))
if r'$PleIo':
    a += ['--ple-io', r'$PleIo']
if r'$DumpRouting':
    a += ['--dump-routing', r'$DumpRouting']
if $LookupChain > 0:
    a += ['--lookup-chain', '$LookupChain']
json.dump(cfg, open(r'$CfgPath', 'w', encoding='utf-8'), indent=2, ensure_ascii=False)
print('Config written:', r'$CfgPath')
print('Engine log:', log_path)
"@

$env:PYTHONPATH = $ServeRoot
if (-not $NoEosBias -and -not $env:STRATA_EOS_BIAS) { $env:STRATA_EOS_BIAS = "-0.3" }
# Fast + accurate verification (STRATA_LENIENT_M=3, TAU=0.25): maintains ~40 tok/s with k8v4 KV.
if (-not $env:STRATA_LENIENT_M) { $env:STRATA_LENIENT_M = "3" }
if (-not $env:STRATA_LENIENT_TAU) { $env:STRATA_LENIENT_TAU = "0.25" }
# DRY (Don't Repeat Yourself) sampler with Japanese/Markdown sequence breakers (prompt copying untouched).
if (-not $env:STRATA_DRY_BREAKERS -and (Test-Path -LiteralPath $DryBreakersBin)) { $env:STRATA_DRY_BREAKERS = $DryBreakersBin }
if (-not $env:STRATA_DRY_MULT) { $env:STRATA_DRY_MULT = "0.8" }
if (-not $env:STRATA_DRY_BASE) { $env:STRATA_DRY_BASE = "1.75" }
if (-not $env:STRATA_DRY_ALLOW) { $env:STRATA_DRY_ALLOW = "3" }
if (-not $env:STRATA_DRY_LAST_N) { $env:STRATA_DRY_LAST_N = "1024" }
$BindHost = if ($env:STRATA_HOST) { $env:STRATA_HOST } else { "127.0.0.1" }
$SrvArgs = @("-m", "serve.server", "--engine", "strata", "--config", $CfgPath, "--port", "$Port", "--host", $BindHost)
if ($BindHost -notin @("127.0.0.1", "localhost", "::1")) {
    $ApiKey = if ($env:STRATA_API_KEY) { $env:STRATA_API_KEY } else { "local" }
    $SrvArgs += @("--api-key", $ApiKey)
    Write-Host "LAN access ON (host=$BindHost, api-key=$ApiKey) -> open http://<PC-LAN-IP>:$Port/ from smartphone" -ForegroundColor Yellow
}
Write-Host "Starting OpenAI/Anthropic-compatible server at http://${BindHost}:$Port/v1 (Ctrl+C to stop)..." -ForegroundColor Green
Push-Location $ServeRoot
try {
    python @SrvArgs
} finally {
    Pop-Location
}
