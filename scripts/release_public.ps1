<#
.SYNOPSIS
  Release main's current tree to the public remote as ONE new commit (no private history).
.EXAMPLE
  .\scripts\release_public.ps1 -Message "release: summary"          # check + commit + push
  .\scripts\release_public.ps1 -Message "x" -DryRun                 # check only
#>
param(
  [Parameter(Mandatory = $true)][string]$Message,
  [switch]$DryRun
)
$ErrorActionPreference = 'Stop'
Set-Location (Split-Path -Parent $PSScriptRoot)

if (git status --porcelain) { throw "Working tree is dirty. Commit to main first." }
if ((git rev-parse --abbrev-ref HEAD) -ne 'main') { throw "Run on the main branch." }

# 1. Personal path / private IP check (tracked files only; pattern is split so this file does not match itself)
$pat = '(01_My' + '_Files|202611_Modei' + '_Reserch|C:/Us' + 'ers/|192\.168\.\d+\.\d+)'
$hits = git grep -nE $pat
if ($hits) { $hits; throw "Personal paths found. Fix them and commit before releasing." }
Write-Host "[ok] no personal paths"
if ($DryRun) { Write-Host "[dry-run] stop before commit/push"; exit 0 }

# 2. One squashed commit on top of public, then push (never 'git push public main')
$tree   = git rev-parse "main^{tree}"
$parent = git rev-parse public
if ((git rev-parse "$parent^{tree}") -eq $tree) { Write-Host "public already up to date"; exit 0 }
$c = git commit-tree $tree -p $parent -m $Message
git branch -f public $c
git push public public:main
if ($LASTEXITCODE -ne 0) { throw "push failed" }
git log --oneline -n 3 public
