---
name: release-public
description: Release the current main to the public GitHub remote as a single history-free commit, with a personal-path check. Use when the user asks to push / publish / release to public.
---

# Release to public

Private history stays local (`origin` is not registered; do not push private). Public gets one squashed commit per release.

1. Commit all work to `main` first (working tree must be clean). Research results go in `results/`, notes in `docs/RESEARCH_NOTE.md`; ignore large/regenerable output in `.gitignore`.
2. Dry run: `pwsh scripts/release_public.ps1 -Message "x" -DryRun` — fails if personal paths (the local workspace path, user home paths, private IPs) are tracked. Fix them with repo-relative paths (scripts: derive root from `$0` / `__file__`; result logs: replace with `<repo>\`).
3. Release: `pwsh scripts/release_public.ps1 -Message "release: <short summary>"`.
4. NEVER run `git push public main` (leaks full history); the script uses `public:main`.

Tips learned:
- Read files as UTF-8 (`Get-Content -Encoding utf8`, or Python). Mojibake in PowerShell output is a display issue, not a file issue.
- `bash.exe` on PATH is the WSL stub; use `C:\Program Files\Git\bin\bash.exe` for `bash -n`.
- Before claiming README is current, compare its numbers with the latest `docs/RESEARCH_NOTE.md` section (Known Limitations, car-wash, speed).
