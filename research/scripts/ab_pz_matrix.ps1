$Root = '.'; Set-Location "$Root\scripts"
$up = "$Root\sync_strata_lab\engine\data\expert-profile-upstream.bin"
& .\ab_puzzle.ps1 -Tag base_noguard -Cache 48 -Reserve 512 -Profile $up -Extra @('-NoEosGuard','-NoEosBias')
& .\ab_puzzle.ps1 -Tag base_guard -Cache 48 -Reserve 512 -Profile $up -Extra @('-NoEosBias')
& .\ab_puzzle.ps1 -Tag base_guard_b2 -Cache 48 -Reserve 512 -Profile $up
'done' | Out-File "$Root\logs\pz_matrix_done.txt"
