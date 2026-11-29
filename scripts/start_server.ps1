# start_server.ps1 - Unified launcher (foreground default, or -Background / stop / status) for Sync-XS 6GB Lab.
# Called by start.bat. ASCII only for Windows PowerShell 5.1 compatibility.
param(
    [ValidateSet('start', 'stop', 'status')]
    [string]$Action = 'start',
    [ValidateSet(8192, 16384, 32768, 65536, 131072, 262144)]
    [int]$MaxContext = 65536,
    [int]$Port = 8080,
    [int]$ResidentBudgetGiB = 0,
    [int]$FastPrefill = 1,
    [string]$Profile = '',
    [switch]$Background,
    [switch]$Uncensored,
    [ValidateSet('', 'none', 'low', 'medium', 'high')]
    [string]$Thinking = '',
    [int]$ReadyTimeoutSec = 300
)

Set-StrictMode -Version Latest
$ErrorActionPreference = 'Stop'

$Root = Split-Path $PSScriptRoot -Parent
$StartScript = Join-Path $PSScriptRoot 'start_sync_xs_fast.ps1'
$LogDir = Join-Path $Root 'logs'
$PidFile = Join-Path $LogDir 'server.pid'
$EngineDirs = @((Join-Path $Root 'sync_strata_lab\engine_patched'), (Join-Path $Root 'sync_strata_lab\engine'))
$BaseUrl = "http://127.0.0.1:$Port/v1"

function Test-Health {
    try {
        $r = Invoke-WebRequest -UseBasicParsing -Uri "http://127.0.0.1:$Port/health" -TimeoutSec 2
        return ($r.StatusCode -eq 200)
    } catch {
        return $false
    }
}

function Get-ServerProcesses {
    $all = @(Get-CimInstance Win32_Process)
    $own = @()
    if (Test-Path -LiteralPath $PidFile) {
        $rootPid = [int](Get-Content -LiteralPath $PidFile -Raw)
        $queue = @($rootPid)
        while ($queue.Count -gt 0) {
            $p = $queue[0]
            $queue = @($queue | Select-Object -Skip 1)
            $own += @($all | Where-Object { $_.ProcessId -eq $p })
            $queue += @($all | Where-Object { $_.ParentProcessId -eq $p } | ForEach-Object { $_.ProcessId })
        }
    }
    foreach ($proc in $all) {
        if (($proc.Name -ne 'strata.exe' -and $proc.Name -ne 'strata-vision.exe') -or -not $proc.ExecutablePath) { continue }
        foreach ($dir in $EngineDirs) {
            if ($proc.ExecutablePath.StartsWith($dir, [StringComparison]::OrdinalIgnoreCase)) { $own += $proc; break }
        }
    }
    return @($own | Sort-Object ProcessId -Unique)
}

function Show-Usage {
    Write-Host ''
    Write-Host "  OpenAI / Anthropic API : $BaseUrl"
    Write-Host "  Web UI                 : http://127.0.0.1:$Port/"
    Write-Host '  256K mode              : start.bat 256k'
    Write-Host '  Background mode        : start.bat bg'
    Write-Host '  Uncensored mode        : start.bat uncensored'
    Write-Host '  Stop                   : close window / Ctrl+C (or start.bat stop)'
}

switch ($Action) {
    'status' {
        if (Test-Health) { Write-Host "Running on port $Port."; Show-Usage; exit 0 }
        Write-Host "Not running on port $Port."
        exit 1
    }
    'stop' {
        $procs = @(Get-ServerProcesses)
        if ($procs.Count -eq 0) { Write-Host 'Nothing to stop.'; exit 0 }
        foreach ($p in $procs) {
            Stop-Process -Id $p.ProcessId -Force -ErrorAction SilentlyContinue
            Write-Host "Stopped $($p.Name) (PID $($p.ProcessId))"
        }
        Remove-Item -LiteralPath $PidFile -ErrorAction SilentlyContinue
        exit 0
    }
    'start' {
        if (Test-Health) { Write-Host "Already running on port $Port."; Show-Usage; exit 0 }
        New-Item -ItemType Directory -Force -Path $LogDir | Out-Null

        if (-not $Background) {
            Set-Content -LiteralPath $PidFile -Value $PID -Encoding ASCII
            Write-Host "Starting Sync-XS server in foreground (ctx=$MaxContext, FastPrefill=$FastPrefill, Uncensored=$Uncensored)..."
            Write-Host "Close this window or press Ctrl+C to stop. (Background mode: start.bat bg)"
            $fgParams = @{
                MaxContext        = $MaxContext
                Port              = $Port
                ResidentBudgetGiB = $ResidentBudgetGiB
            }
            if ($FastPrefill) { $fgParams['FastPrefill'] = $true }
            if ($Uncensored) { $fgParams['Uncensored'] = $true }
            if ($Thinking) { $fgParams['Thinking'] = $Thinking }
            if ($Profile) { $fgParams['Profile'] = $Profile }
            try {
                & $StartScript @fgParams
                $code = if ($null -ne $LASTEXITCODE) { $LASTEXITCODE } else { 0 }
                exit $code
            } finally {
                if ((Test-Path -LiteralPath $PidFile) -and ((Get-Content -LiteralPath $PidFile -Raw).Trim() -eq "$PID")) {
                    Remove-Item -LiteralPath $PidFile -ErrorAction SilentlyContinue
                }
            }
        }

        $stamp = Get-Date -Format 'yyyyMMdd-HHmmss'
        $outLog = Join-Path $LogDir "server_$stamp.log"
        $errLog = Join-Path $LogDir "server_$stamp.err.log"
        $shell = if (Get-Command pwsh -ErrorAction SilentlyContinue) { 'pwsh' } else { 'powershell' }

        $argList = @(
            '-NoProfile', '-ExecutionPolicy', 'Bypass',
            '-File', $StartScript,
            '-MaxContext', $MaxContext,
            '-Port', $Port,
            '-ResidentBudgetGiB', $ResidentBudgetGiB
        )
        if ($FastPrefill) { $argList += '-FastPrefill' }
        if ($Uncensored) { $argList += '-Uncensored' }
        if ($Thinking) { $argList += @('-Thinking', $Thinking) }
        if ($Profile) { $argList += @('-Profile', $Profile) }

        $proc = Start-Process -FilePath $shell -ArgumentList $argList -WindowStyle Hidden `
            -RedirectStandardOutput $outLog -RedirectStandardError $errLog -PassThru
        Set-Content -LiteralPath $PidFile -Value $proc.Id -Encoding ASCII
        Write-Host "Starting Sync-XS server (ctx=$MaxContext, FastPrefill=$FastPrefill, Uncensored=$Uncensored, PID=$($proc.Id))..."
        Write-Host 'Wait 1-3 minutes while experts load into RAM...'

        $deadline = (Get-Date).AddSeconds($ReadyTimeoutSec)
        while ((Get-Date) -lt $deadline) {
            if ($proc.HasExited) {
                Write-Host "Server exited early (code $($proc.ExitCode)). Check $errLog" -ForegroundColor Red
                exit 1
            }
            try {
                $h = Invoke-RestMethod -Uri "http://127.0.0.1:$Port/health" -TimeoutSec 2
                if ($h.loaded) {
                    Write-Host 'Ready.' -ForegroundColor Green
                    Show-Usage
                    exit 0
                }
            } catch {}
            Start-Sleep -Seconds 3
        }
        Write-Host "Timed out after $ReadyTimeoutSec s. Check $outLog" -ForegroundColor Yellow
        exit 1
    }
}
