$Root = '.'; Set-Location "$Root\scripts"
$up = "$Root\sync_strata_lab\engine\data\expert-profile-upstream.bin"
$wl = "$Root\sync_strata_lab\engine\data\expert-profile-workload.bin"
$cfgs = @(
  @('m_up48r512', 48, 512, $up),
  @('m_wl48r512', 48, 512, $wl),
  @('m_wl48r1024', 48, 1024, $wl),
  @('m_wl96r1024', 96, 1024, $wl)
)
foreach ($c in $cfgs) { powershell -NoProfile -File ab_profile.ps1 $c[0] $c[1] $c[2] $c[3] 2 }
'matrix done' | Out-File "$Root\logs\matrix_done.txt"
