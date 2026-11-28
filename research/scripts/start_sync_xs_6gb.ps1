param(
    [ValidateSet(0, 4, 7)]
    [int]$TailSkip = 7,
    [ValidateSet(16384, 32768, 65536, 131072)]
    [int]$MaxContext = 65536,
    [int]$Port = 8080,
    [int]$ResidentBudgetGiB = 18,
    [switch]$Uncensored,
    [switch]$SkipRamSqueeze,
    # Cache-aware routing for R7: 96 VRAM expert slots + STRATA_ROUTE_RESIDENT (RESEARCH_NOTE.md section 7:
    # R7 17.3 -> 21.8 tok/s, same quality). With R4 it does not help; R4 alone stays fastest.
    [switch]$CacheRoute,
    [double]$RouteMargin = 4.0
)

$ErrorActionPreference = "Stop"
$Root = Split-Path $PSScriptRoot -Parent
$Lab = Join-Path $Root "sync_strata_lab"
$ServeRoot = Join-Path $Lab "engine\serve"
$CfgPath = Join-Path $Lab "sync_xs_6gb_serve_config.json"
$UncensoredPy = if ($Uncensored) { "True" } else { "False" }
$ExpertCache = if ($CacheRoute) { "96" } else { "48" }
$ExtraEnvPy = if ($CacheRoute) { "{'STRATA_ROUTE_RESIDENT': '$([string]::Format([cultureinfo]::InvariantCulture, '{0}', $RouteMargin))'}" } else { "{}" }

if (-not $SkipRamSqueeze) {
    Write-Host "[1/2] Running gentle RAM Squeeze (trim idle working sets)..." -ForegroundColor Cyan
    python -c "import sys; sys.path.insert(0, r'$Lab\launcher'); import ramsqueeze; r = ramsqueeze.run(mode='trim'); print('RAM squeeze: freed %.1f GiB (free RAM %.1f -> %.1f GiB, %.1fs)' % (r.get('freed_gib', 0), r.get('before_gib', 0), r.get('after_gib', 0), r.get('seconds', 0)))"
}

Write-Host "[2/2] Generating 6GB VRAM Golden Config (Sync-XS 512E + Full PLE, Ctx=$MaxContext, TailSkip=R$(if($TailSkip -eq 0){10}else{$TailSkip}), Uncensored=$Uncensored, CacheRoute=$CacheRoute$(if($CacheRoute){" margin $RouteMargin"}), Port=$Port)..." -ForegroundColor Cyan
python -c @"
import sys
sys.path.insert(0, r'$Root\scripts')
from bench_sync_xs_6gb import build_config
cfg_path, log_path = build_config(
    port=$Port,
    use_mtp=False,
    dflash2_pack='',
    expert_cache='$ExpertCache',
    vram_reserve_mib=512,
    max_context=$MaxContext,
    kv_format='q4_0',
    prefill_chunk='256',
    suffix_draft=2,
    resident_budget_gib=$ResidentBudgetGiB,
    pool_cores='',
    tail_skip_default=$TailSkip,
    buffered_file_tier=True,
    no_hc_q8=False,
    extra_env=$ExtraEnvPy,
    kv_resident=0,
    uncensored=$UncensoredPy,
)
import shutil
shutil.copyfile(cfg_path, r'$CfgPath')
print('Config written:', r'$CfgPath')
print('Engine log:', log_path)
"@

$env:PYTHONPATH = $ServeRoot
Write-Host "Starting OpenAI/Anthropic-compatible server at http://127.0.0.1:$Port/v1 (Ctrl+C to stop)..." -ForegroundColor Green
Push-Location $ServeRoot
try {
    python -m serve.server --engine strata --config $CfgPath --port $Port
} finally {
    Pop-Location
}
