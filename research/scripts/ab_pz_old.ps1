$Root = '.'; Set-Location "$Root\scripts"
$up = "$Root\sync_strata_lab\engine\data\expert-profile-upstream.bin"
& .\ab_puzzle.ps1 -Tag oldexe_base -Cache 48 -Reserve 512 -Profile $up -Extra @('-NoEosGuard','-NoEosBias')
'done' | Out-File "$Root\logs\pz_old_done.txt"
