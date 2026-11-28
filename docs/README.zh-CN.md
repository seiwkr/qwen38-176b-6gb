[English](../README.md) | [日本語](README.jpn.md) | 中文

# Qwen3.8-Flash-Next (176B) on 6GB VRAM

在 **6GB 及以上显存**＋**16GB–64GB 及以上内存**的 Windows 电脑上运行 176B 多模态 MoE 模型 **`Qwen3.8-Flash-Next`（Sync-XS）** 的启动脚本与引擎优化补丁（已于 **6GB 显存＋32GB 内存**实测，并可根据更大显存/内存自动缩放）。

绕过官方 Sync-Strata 应用的 8GB 显存限制，一键启动本地 **OpenAI / Anthropic 兼容 API（`http://127.0.0.1:8080/v1`）** 与 **浏览器界面**（支持最高 256K 上下文、图像输入与多语言）。

| 模式 | 命令 | 显存 / 内存参考 | 生成（对话 / 代码） | 预填充（长文本 4K+） | 适用场景 |
|---|---|---|---|---|---|
| **标准（64K）** | `start.bat` | 显存 **5.2–5.5 GB** / 内存 **14–16 GB** | **30–45** / **50–62 tok/s** | **220–311 tok/s** | **首选默认**（完整 `16/8` lookup、支持动态显存/内存调节） |
| **128K 上下文** | `start.bat 128k` | 显存 **5.5–5.7 GB** / 内存 **15–18 GB** | **30–45** / **49–62 tok/s** | **220–311 tok/s** | 均衡长上下文（`8/4` lookup＋VMM 草稿头预填充卸载） |
| **256K 长上下文** | `start.bat 256k` | 显存 **5.75 GB** / 内存 **16–20 GB+** | **30–45** / **49–62 tok/s** | **217–311 tok/s** | 超过 128K 长文时使用（`4/0` lookup＋VMM 草稿头卸载） |

> 注：以上为 RTX 3060 6GB＋`build_engine.bat` 补丁引擎的实测值（未打补丁约为一半；短文本与图像输入预填充约 55–100 tok/s）。
> 注：**补充（已验证环境）**：仅在 **Windows 11 + 32GB 内存 + RTX 3060 Laptop (6GB 显存)** 上完成实机验证（已实现其他显存/内存容量的自动缩放逻辑，但未在其他硬件上实测）。
> 注：**实测精度（RTX 3060 6GB、补丁引擎）**：**HumanEval Pass@1 `92.7%`（152/164）**，平均 **43.9 tok/s**（[bench_humaneval.py](../scripts/bench_humaneval.py)、无 Agent 的 0-shot 单轮生成、`T=0.0`、`reasoning_budget=768`；[结果 JSON](../results/humaneval_sync_xs_summary.json)）。

---

## 快速开始（3 步）

### 环境要求
- **系统 / Python**：Windows 11 / Python 3.10+
- **GPU**：NVIDIA **6GB 及以上显存**（支持 CUDA 13 驱动）
- **内存 / 硬盘**：**32GB 内存**（建议可用 14GB+）/ **65GB 以上可用空间**

### 1. 初始化下载（仅首次）
自动下载模型、引擎、Vision 组件与所需 Python 依赖。

```powershell
git clone https://github.com/seiwkr/qwen38-176b-6gb.git
cd qwen38-176b-6gb
.\setup.bat
```

### 2. 启动服务
首次启动需 2–3 分钟生成本地优化缓存，看到 `ready:` 即启动完成。终端会实时显示速度与状态日志，**关闭窗口（×）或按 `Ctrl+C` 即可停止**。

```powershell
.\start.bat            # 标准模式（64K、开启 Vision、前台显示日志／关窗即停）
.\start.bat 128k       # 128K 均衡长上下文模式（8/4 lookup）
.\start.bat 256k       # 256K 长上下文模式
.\start.bat uncensored # 开启拒绝降低（首次自动下载 480 KB 低失真 Huihui 向量；可与 128k / 256k / bg 组合）
.\start.bat bg         # 后台启动（日志输出至 logs/）
.\start.bat status     # 查看运行状态
.\start.bat stop       # 停止服务（用于后台模式等）
```
> 注：直接修改 `start.bat` 顶部的默认配置行（`MAXCONTEXT` / `UNCENSORED` / `BG` 等）即可自定义双击启动时的默认选项。

### 3. 连接使用
**只需在任意 OpenAI / Anthropic 兼容客户端中填写 API 即可使用**（如 Cline、Continue、Open WebUI、自写脚本等）：

- **API 配置**：
  - **Base URL**：`http://127.0.0.1:8080/v1`
  - **模型名**：`qwen3.8-flash-next-sync-xs`
  - **API Key**：任意占位符（如 `local`）
- **浏览器界面**：`http://127.0.0.1:8080/`（支持图片上传）
- **客户端配置示例（按需复制使用）**：
  - **Codex CLI**：将 [configs/codex/local.config.toml](../configs/codex/local.config.toml) 复制为 `config.toml`，并设置 `CODEX_HOME=<该目录>` 后运行 `codex`
  - **OpenCode**：将 [configs/opencode/opencode.json](../configs/opencode/opencode.json) 复制到 `~/.config/opencode/opencode.json`（含本地 Strata 配置与可选 Playwright MCP）

---

## 推荐：一键编译补丁引擎（提速 1.5–2 倍）

若已安装 Visual Studio 2022 Build Tools（C++）与 CUDA 13 Toolkit，运行 `build_engine.bat` 即可自动拉取源码、打补丁、编译并部署（节省约 550 MiB 显存、提速 1.5–2 倍、VMM 草稿头预填充卸载支持 128K/256K 多轮高速预填充、极小 1 槽显存回退、带分隔符的两级 DRY 采样器与强化 EOS 防护）。

```powershell
.\build_engine.bat check   # 仅检查环境依赖与 GPU 架构
.\build_engine.bat         # 自动检测并编译部署（可指定架构，例如 .\build_engine.bat 89）
```

---

## 详细文档与权重显存分布

- **手动编译与高级选项**：[BUILD_ENGINE.md](BUILD_ENGINE.md)
- **完整实验记录与基准测试**：[RESEARCH_NOTE.md](RESEARCH_NOTE.md)（日文）

<details>
<summary>查看 GPU 显存 / 系统内存的权重分布明细</summary>

- **GPU 显存（常驻权重约 2.3 GiB）**：Dense 权重 `1.84 GiB`（补丁后）＋输出头 `0.33 GiB`＋MTP 草稿 Dense `0.11 GiB`。加上 KV 缓存（6GB–8GB 显存在 64K–256K 模式下仅约 `0.15 GiB` 常驻显存，其余流式存放至内存）、状态缓存（`0.11 GiB`）、CUDA 工作区与 Windows 桌面开销，**至少需要 6GB 显存**。剩余空闲显存会自动用于 GPU 专家缓存以提升速度。
- **系统内存 / SSD**：512 专家（`20.5 GB`）存于内存（按总内存与空闲内存自动调整，如 32GB 内存约 8 GiB、64GB+ 最高 21 GiB 全常驻）＋SSD，PLE（`30.5 GB`）从 SSD 按需读取。
- **自动缩放与手动控制位置（12GB+ 显存・Lookup・动态显存/内存）**：集中于 [scripts/start_sync_xs_fast.ps1](../scripts/start_sync_xs_fast.ps1)。在 **12GB+ 显存** 显卡上，所有上下文长度（64K/128K/256K）会自动开启完整 `16/8` lookup，且 64K 下 KV 全驻显存（`KvResident=0`）。如需手动覆写，可使用启动参数（`-LookupMaxT` / `-LookupChain` / `-ResidentBudgetGiB` / `-VramReserveMiB`）或环境变量（`STRATA_QL_VRAM_PRESSURE=0` / `STRATA_QL_RAM_ELASTIC=0` / `STRATA_DRY_MULT=0`）。

</details>

---

## 致谢与上游分工

本项目建立在以下优秀上游开源项目与模型成果之上，不自行制作或重新分发模型权重与推理引擎本体。谨向所有上游作者致以诚挚感谢。

| 项目 / 作者 / 论文 | 上游提供与参考方法 | 本仓库新增与优化 |
|---|---|---|
| **[Sync-Strata](https://github.com/hiruhiru2005/sync-strata) / [sync-strata-engine](https://github.com/hiruhiru2005/sync-strata-engine) / [Sync-XS](https://huggingface.co/hiru2005/Sync-XS) & [Sync-shared](https://huggingface.co/hiru2005/Sync-shared)**（hiruhiru2005） | **实际下载并使用的量化模型包（Sync-XS / Sync-shared）**、Windows CUDA 13 构建、API 服务端 | 绕过 8GB 显存门槛、一键 `.bat` 脚本、6GB 优化补丁（[sync_xs_lab_engine.patch](../patches/sync_xs_lab_engine.patch)） |
| **[Strata](https://github.com/Niko1221/Strata)**（Niko1221） | 显存 / 内存 / SSD 三级卸载与 KV 流式传输推理引擎 | 草稿专家卸载至内存、Dense 量化节省约 550 MiB 显存、VMM 草稿头预填充卸载（+146 MiB）、1 槽极限显存回退、两级 DRY 采样器、强化 EOS 防护 |
| **[Qwen3.8-Flash-Next](https://huggingface.co/Qwen/Qwen3.8-Flash-Next)**（Qwen Team） | `Sync-XS` 所基于的**原始基础模型**（176B 多模态 MoE、512 专家、248K 词表；本仓库不直接下载原模型，而是通过 `Sync-XS` 间接使用） | 保持完整 512 专家架构的 `Sync-XS` 量化版在 6GB 显存下运行 |
| **[llama.cpp](https://github.com/ggml-org/llama.cpp)**（ggml-org / p-e-w） | DRY（Don't Repeat Yourself）采样器算法与提前 EOS 社区诊断（#19513 / #27756） | 参考并移植至 Strata：带最小分隔符的两级 DRY（`scripts/make_dry_breakers.py`）与单反引号/空格 EOS 防护（`scripts/make_eos_guard.py`） |
| **[Unsloth](https://huggingface.co/unsloth/Qwen3.8-Flash-Next-GGUF)** | Vision 视觉投影权重 `mmproj-F16.gguf` | `setup.bat` 自动下载与 CPU 版 Vision 集成 |
| **[alesha-pro](https://huggingface.co/alesha-pro/Qwen3.8-Flash-Next-abliterated-GSQ-RCO-Strata-GGUF) / [huihui-ai](https://huggingface.co/huihui-ai/Huihui-Qwen3.8-Flash-Next-abliterated)** / 论文: [Arditi et al. (2024)](https://arxiv.org/abs/2406.11717), [TIES-Merging (2023)](https://arxiv.org/abs/2306.01708) | 拒绝方向投影（Abliteration）理论、低失真向量（`Huihui-Qwen3.8-Flash-Next-refusal-direction-r.gguf`）及符号一致去噪思路 | 首次运行 `start.bat uncensored` 时自动下载，并与内置向量按元素 AND（符号一致）＋分层置信度加权合成（`scripts/make_consensus_cvec.py`） |

## 许可证
- 本仓库内的脚本、配置、文档与补丁采用 [MIT License](../LICENSE)。
- 模型权重与上游引擎二进制文件不在此分发，请遵守各自上游许可证。
