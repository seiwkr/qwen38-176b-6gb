English | [日本語](docs/README.jpn.md) | [中文](docs/README.zh-CN.md)

# Qwen3.8-Flash-Next (176B) on 6GB VRAM

Launcher scripts and engine optimization patches for running the 176B multimodal MoE model **`Qwen3.8-Flash-Next` (Sync-XS)** on a **6GB+ VRAM** + **16GB–64GB+ RAM** Windows PC (tested on **6GB VRAM + 32GB RAM**, automatically scales to larger GPUs and RAM).

Bypasses the official Sync-Strata app's 8GB VRAM gate and starts a local **OpenAI / Anthropic-compatible API (`http://127.0.0.1:8080/v1`)** and **Web UI** (up to 256K context, Vision, and multilingual support).

| Mode | Command | Typical VRAM / RAM | Decode (Chat / Code) | Prefill (Long 4K+) | When to Use |
|---|---|---|---|---|---|
| **Default (64K)** | `start.bat` | VRAM **5.2–5.5 GB** / RAM **14–16 GB** | **30–45** / **50–62 tok/s** | **220–311 tok/s** | **Recommended default** (full `16/8` lookup, dynamic VRAM/RAM control) |
| **128K Context** | `start.bat 128k` | VRAM **5.5–5.7 GB** / RAM **15–18 GB** | **30–45** / **49–62 tok/s** | **220–311 tok/s** | Balanced long context (`8/4` lookup + VMM draft-head prefill offload) |
| **256K Long Context** | `start.bat 256k` | VRAM **5.75 GB** / RAM **16–20 GB+** | **30–45** / **49–62 tok/s** | **217–311 tok/s** | For >128K prompts (`4/0` lookup, VMM draft-head offload for multi-turn fast prefill) |

> Note: Measured on RTX 3060 6GB with `build_engine.bat` applied (~half speed unpatched; short/image prompts prefill at 55–100 tok/s).
> Note: **Tested environment**: Verified only on **Windows 11 + 32GB RAM + RTX 3060 Laptop (6GB VRAM)**. Auto-scaling for other GPU/RAM configurations is implemented, but not tested on other hardware.
> Note: **Measured Accuracy (RTX 3060 6GB, patched)**: **HumanEval Pass@1 `92.7%` (152/164)** at **43.9 tok/s** avg ([bench_humaneval.py](scripts/bench_humaneval.py), 0-shot without agent/tools, `T=0.0`, `reasoning_budget=768`; [summary JSON](results/humaneval_sync_xs_summary.json)).

---

## Quick Start (3 Steps)

### Requirements
- **OS / Python**: Windows 11 / Python 3.10+
- **GPU**: NVIDIA **6GB+ VRAM** (CUDA 13-capable driver; auto-scales cache, KV streaming, and MTP placement for 8GB–24GB+ GPUs)
- **RAM / Disk**: **32GB RAM** recommended (auto-scales resident expert budget for 16GB–64GB+ RAM) / **65GB+ free disk space**

### 1. Setup (First Time Only)
Downloads the model, engine, Vision files, and required Python packages.

```powershell
git clone https://github.com/seiwkr/qwen38-176b-6gb.git
cd qwen38-176b-6gb
.\setup.bat
```

### 2. Start the Server
The first launch takes 2–3 minutes to build local optimization caches. Wait for `ready:`. The console stays open with live speed/status logs; **close the window or press `Ctrl+C` to stop**.

```powershell
.\start.bat            # Default (64K, Vision ON, foreground with live logs)
.\start.bat 128k       # 128K balanced long-context mode (8/4 lookup)
.\start.bat 256k       # 256K long-context mode
.\start.bat uncensored # Refusal reduction ON (auto-downloads 480 KB low-KL Huihui vector on first run; combinable with 128k/256k/bg)
.\start.bat bg         # Start in background (logs written to logs/)
.\start.bat status     # Check status
.\start.bat stop       # Stop server (e.g., when started with bg)
```
> Note: Edit the default settings block at the top of `start.bat` (`MAXCONTEXT`, `UNCENSORED`, `BG`, etc.) to customize double-click launch defaults.

### 3. Connect
**Just register the API in any OpenAI / Anthropic-compatible app** (Cline, Continue, Open WebUI, custom scripts, etc.):

- **API Settings**:
  - **Base URL**: `http://127.0.0.1:8080/v1`
  - **Model ID**: `qwen3.8-flash-next-sync-xs`
  - **API Key**: any dummy value (e.g., `local`)
- **Web UI**: `http://127.0.0.1:8080/` (supports image attachments)
- **Sample Client Configs** (copy & use as needed):
  - **Codex CLI**: Copy [configs/codex/local.config.toml](configs/codex/local.config.toml) as `config.toml` and launch `codex` with `CODEX_HOME=<that-dir>`
  - **OpenCode**: Copy [configs/opencode/opencode.json](configs/opencode/opencode.json) to `~/.config/opencode/opencode.json` (includes local Strata provider & optional Playwright MCP)

---

## Recommended: Build the Patched Engine (1.5–2× Faster)

With Visual Studio 2022 Build Tools (C++) + CUDA 13 Toolkit installed, `build_engine.bat` clones the upstream engine, applies the patch, builds, and installs it automatically (~550 MiB less VRAM, 1.5–2× faster decode, VMM draft-head prefill offload for 128K/256K multi-turn fast prefill, minimal 1-slot VRAM fallback, 2-tier DRY sampler with sequence breakers, hardened EOS guard, and uncensored control-vector controls).

```powershell
.\build_engine.bat check   # Check prerequisites and GPU arch only
.\build_engine.bat         # Auto-detect and build (or e.g. .\build_engine.bat 89 for sm_89)
```

---

## Docs & Memory Placement Details

- **Manual Build & Advanced Options**: [docs/BUILD_ENGINE.md](docs/BUILD_ENGINE.md)
- **Full Experiments & Benchmarks**: [docs/RESEARCH_NOTE.md](docs/RESEARCH_NOTE.md) (Japanese)

<details>
<summary>Weight & Memory Breakdown (GPU VRAM vs. System RAM / SSD)</summary>

- **GPU VRAM (~2.3 GiB resident weights)**: Dense weights `1.84 GiB` (patched) + Output head `0.33 GiB` + MTP draft dense `0.11 GiB`. Adding KV cache (in 64K–256K mode on 6GB–8GB GPUs only `~0.15 GiB` stays in VRAM while the rest streams to RAM), state buffers (`0.11 GiB`), CUDA workspace, and Windows desktop overhead requires **at least 6GB VRAM**. Remaining free VRAM is automatically allocated to GPU expert cache for speed.
- **System RAM / SSD**: The 512 experts (`20.5 GB`) live in RAM (auto-sized from total/free RAM, e.g. 8 GiB on 32GB RAM and up to full 21 GiB resident on 64GB+ RAM) + SSD, and PLE (`30.5 GB`) is streamed on demand from SSD.
- **Auto-Scaling & Manual Controls (12GB+ VRAM, Lookup, Dynamic VRAM/RAM)**: Configured in [scripts/start_sync_xs_fast.ps1](scripts/start_sync_xs_fast.ps1). On **12GB+ VRAM** GPUs, full `16/8` lookup is automatically enabled at all context lengths (64K/128K/256K) and 64K keeps KV fully in VRAM (`KvResident=0`). Override anytime via CLI flags (`-LookupMaxT`, `-LookupChain`, `-ResidentBudgetGiB`, `-VramReserveMiB`) or env vars (`STRATA_QL_VRAM_PRESSURE=0`, `STRATA_QL_RAM_ELASTIC=0`, `STRATA_DRY_MULT=0`).

</details>

---

## Known Limitations (1.4-bit Quantization)

- **Thinking OFF is weak on counter-intuitive / trick common-sense reasoning**: Because `Sync-XS` compresses all 512 experts to ~1.4-bit, direct zero-thinking answers easily fall for surface priors.
  - *Example (Car Wash Test)*: *"I want to wash my car at a gas station 50m away — should I drive or walk?"*
    - **Thinking OFF (`none`)**: **0/12** — answers *"Walk, 50m is too close to drive"* even with all extra 6GB compression disabled (`-NoDenseQ4K -NoHcQ4 -KvFormat int8 -TailSkip 0`).
    - **Thinking ON (`low` 512-token budget / `medium` 2048-token budget)**: **mostly correct (3/4 in one run, ~6/6 in another; small n)** — reasons that the car itself must be brought to the gas station to be washed.
  - Use **`Thinking = low` (auto 512-token budget)** or **`medium` (default, 2048-token budget)** whenever reasoning accuracy matters.
- **Code generation without a system prompt can be unstable**: In the "write `is_prime(n)`" probe (Thinking none/low, T=0, loosely auto-graded, n=12), 10/12 outputs contained at least one correct function, but 5/12 hit the token limit or repeated. Cause is mainly the TailSkip keep-count (`R`, default 4); a larger `R` (e.g. R7/SpecRank 4) cuts runaway roughly in half in the research runs but has not been validated on the car-wash test, the 7-question suite, or HumanEval, so the default is unchanged. See `docs/RESEARCH_NOTE.md` §9-57 onward.
- **KV cache quantization**: Default KV format is **`k8v4`** (Key=INT8, Value=Q4_0) to prevent long-context (10K–26K+) repetition loops observed under `q4_0` KV.

---

## Acknowledgments & Attribution

This project builds on the upstream open-source projects and public models below. Model weights and engine binaries are not authored or redistributed here — heartfelt thanks to all upstream contributors.

| Project / Author / Paper | Provided Upstream / Reference | Added / Modified in This Repo |
|---|---|---|
| **[Sync-Strata](https://github.com/hiruhiru2005/sync-strata) / [sync-strata-engine](https://github.com/hiruhiru2005/sync-strata-engine) / [Sync-XS](https://huggingface.co/hiru2005/Sync-XS) & [Sync-shared](https://huggingface.co/hiru2005/Sync-shared)** (hiruhiru2005) | **The quantized model packs actually downloaded & used (Sync-XS / Sync-shared)**, Windows CUDA 13 build, API server | CLI bypass for 8GB VRAM gate, unified `.bat` launchers, 6GB engine patch ([sync_xs_lab_engine.patch](patches/sync_xs_lab_engine.patch)) |
| **[Strata](https://github.com/Niko1221/Strata)** (Niko1221) | 3-tier VRAM / RAM / SSD offload & KV-streaming inference engine | Draft expert RAM offload, ~550 MiB Dense quantization savings, VMM draft-head prefill offload (+146 MiB), 1-slot tight-VRAM fallback, 2-tier DRY sampler, hardened EOS guard |
| **[Qwen3.8-Flash-Next](https://huggingface.co/Qwen/Qwen3.8-Flash-Next)** (Qwen Team) | **Original base model** behind `Sync-XS` (176B multimodal MoE, 512 experts, 248K vocab; not downloaded directly here — used via `Sync-XS`) | Runs the unpruned 512-expert `Sync-XS` quantization in 6GB VRAM |
| **[llama.cpp](https://github.com/ggml-org/llama.cpp)** (ggml-org / p-e-w) | DRY (Don't Repeat Yourself) sampler algorithm & community premature-EOS diagnostics (#19513 / #27756) | Adapted 2-tier DRY sampler with minimal sequence breakers (`scripts/make_dry_breakers.py`) and backtick/space EOS guard (`scripts/make_eos_guard.py`) into Strata |
| **[Unsloth](https://huggingface.co/unsloth/Qwen3.8-Flash-Next-GGUF)** | Vision `mmproj-F16.gguf` | Auto-download in `setup.bat` and CPU Vision integration |
| **[alesha-pro](https://huggingface.co/alesha-pro/Qwen3.8-Flash-Next-abliterated-GSQ-RCO-Strata-GGUF) / [huihui-ai](https://huggingface.co/huihui-ai/Huihui-Qwen3.8-Flash-Next-abliterated)** / Papers: [Arditi et al. (2024)](https://arxiv.org/abs/2406.11717), [TIES-Merging (2023)](https://arxiv.org/abs/2306.01708) | Refusal-direction projection method, low-KL vector (`Huihui-Qwen3.8-Flash-Next-refusal-direction-r.gguf`), and sign-agreement noise-filtering insight | Auto-downloaded and synthesized via elementwise AND (sign agreement) + layerwise confidence weighting with the bundled vector (`scripts/make_consensus_cvec.py`) on first `start.bat uncensored` run |

## License
- Scripts, configs, docs, and patches in this repository are under the [MIT License](LICENSE).
- Model weights and upstream engine binaries are not redistributed; follow their respective licenses.
