# Windows / Surface Book 3 profile (Qwen4 on llama.cpp)

This profile runs the same hybrid local + Claude stack (LiteLLM router,
claude-proxy, cost ledger, dashboard) on a **Microsoft Surface Book 3,
32 GB RAM, Windows 11**. MLX and Metal are unavailable there, so local
inference runs on **llama.cpp with CUDA offload** instead of
Ollama/MLX. The macOS install is unchanged; its rendered LiteLLM config
is byte-identical to before.

| | Mac profile | Surface Book 3 profile |
| --- | --- | --- |
| Profile file | written by `scripts/00-detect.sh` | `config/profiles/surface-book-3.env` |
| Local backend | Ollama (`LOCAL_BACKEND=ollama`) | one `llama-server` (`LOCAL_BACKEND=llamacpp`) |
| Local model | Qwen3-Coder-Next 80B | **Qwen4-35B-A3B**, Unsloth `UD-IQ4_XS` / `UD-Q3_K_XL` GGUF |
| Local tiers | `local-long` (+ Ollama extras) | `local-fast` (thinking off) and `local-long` (thinking on) |
| Local context | 131,072 | 32,768 (prompts above escalate to Claude) |
| Services | launchd + `make` | `scripts\windows\*.ps1` |
| Claude auth | macOS keychain | `%USERPROFILE%\.claude\.credentials.json` or `ANTHROPIC_API_KEY` |

## Why this model and quant

Qwen4-35B-A3B (released 2026-12-04, Apache 2.0) is the **only open-weight
Qwen4 model** so far. Qwen has announced smaller sizes without dates, and
a dense Qwen4-27B exists in `transformers` but has no weights yet. It is
a mixture-of-experts model: 35B parameters with about 3B active per token,
plus a 20B n-gram "engram" table and a 2B MTP head. Two properties make it
practical on a 32 GB laptop with a 4-6 GB GPU:

- **The engram table stays on SSD.** llama.cpp's
  `--lazy-mode on -ot per_layer_token_embd=CPU` reads table rows from the
  mmapped file per token. In a measured test this cut process RSS from
  14.7 GiB to 1.3 GiB at no decode cost. Keep the GGUF on the internal
  NVMe SSD.
- **Only 8 of 256 experts fire per token**, so leaving the experts in
  system RAM costs far less than it would for a dense model.
  `llama-server`'s default `--fit` keeps the attention and shared layers
  in VRAM and spills experts to RAM automatically.

Unsloth's numbers for the quants that fit (memory = weights resident with
the engram on disk; KLD = mean divergence from BF16, lower is better):

| Quant | Download | Resident | Mean KLD | Used when |
| --- | --- | --- | --- | --- |
| `UD-IQ4_XS` | 32.0 GB | ~20.5 GB | 0.053 | GTX 1660 Ti 6 GB (default) |
| `UD-Q3_K_XL` | 30.9 GB | ~19.4 GB | 0.057 | GTX 1650 4 GB or no NVIDIA GPU |
| `UD-Q2_K_XL` | 27.7 GB | ~16.2 GB | 0.093 | manual fallback if RAM is tight |
| `UD-Q4_K_XL` | 36.2 GB | ~24.7 GB | 0.038 | too big for 32 GB plus Windows |

Ollama has `qwen4:35b-a3b` (Ollama ≥ 0.40.21), but it only ships a
36-37 GB Q4_K_M build. Its defaults (MTP draft 4, 32K context) spilled
badly even on a 24 GB GPU (21 tok/s against 146 tok/s after tuning), and
it exposes no per-tensor placement. That is why llama.cpp is the backend
here.

### Realistic speed and context on this laptop

These are **estimates**, not measurements; nobody has benchmarked this
model on a Surface Book 3 yet. Run `status.ps1 -Smoke` and read
`.logs\llama-server.err.log` for real numbers.

- **Decode: ~6-12 tok/s** on the 1660 Ti, ~5-10 tok/s on the 1650.
  Each token reads about 1B routed-expert parameters (~0.6 GB at
  4-bit) from LPDDR4x-3733 (≈60 GB/s peak). The 4-core 15-25 W CPU and
  per-layer CPU/GPU hand-offs, not memory size, set the limit.
- **Prefill: ~80-250 tok/s.** A 2K-token prompt is ~10-25 s; a 25K-token
  Cline turn is ~2-5 minutes cold. The prompt cache makes follow-up turns
  in the same conversation much cheaper.
- **Context: 32K configured, 64K possible.** The KV cache is small
  (~20 KB/token at f16, ~10 KB/token at q8_0, because only 10 of 40
  layers are full attention), so 64K costs well under 1 GB. Prefill time
  is the real limit. Above `ROUTE_LONG_MAX` (32K) the router escalates to
  Claude, and the saturation guard escalates Cline tasks at ~25K. The
  model's native 1M context is irrelevant on this hardware.
- **Cold start:** the first request after `start.ps1` pages ~20 GB in from
  SSD and can take a few minutes.

## Install

Prerequisites: Windows 10/11 x64, an NVIDIA driver new enough for CUDA
12.4 (any 2024+ Game Ready or Studio driver), `git`, and **~40 GB free on
the internal SSD**. Python is not required up front, because the installer
fetches `uv`, which brings Python 3.12.

```powershell
Set-ExecutionPolicy -Scope CurrentUser RemoteSigned
git clone https://github.com/mfranklin1/MacM4LocalAgent.git
cd MacM4LocalAgent
.\scripts\windows\install.ps1          # ~32 GB model download; re-run to resume
.\scripts\windows\start.ps1
.\scripts\windows\status.ps1 -Smoke
```

`install.ps1` detects RAM and VRAM, picks the quant (`-Quant` overrides),
downloads the newest llama.cpp `win-cuda-12.4` build plus its CUDA
runtime, downloads the GGUF shards, writes `config\detected.env`, and
renders `config\litellm-config.rendered.yaml`. It also replaces the
repo's `config\router` / `config\cost` symlinks, which Git on Windows
checks out as text files, with directory junctions.

Stop with `.\scripts\windows\stop.ps1`. Logs and pid files are in `.logs\`.

### Claude escalation

- **Subscription (default):** sign in to Claude Code on the Surface Book
  once. claude-proxy reads `%USERPROFILE%\.claude\.credentials.json`
  (override with `CLAUDE_CREDENTIALS_FILE`).
- **API key:** `setx ANTHROPIC_API_KEY sk-ant-...`, set
  `CLAUDE_AUTH_MODE="apikey"` in `config\detected.env`, then restart.
  The key is also needed for the Sonnet/Opus big-context tiers, as on the Mac.

### Clients

Point Cursor or Cline at `http://127.0.0.1:4000/v1`, model `hybrid-auto`
(`gpt-hybrid-auto` in Cursor). You can also pin `local-fast`, `local-long`
or any Claude alias. Dashboard: <http://127.0.0.1:4001>.

### Start at logon (optional)

```powershell
$a = New-ScheduledTaskAction -Execute powershell.exe -Argument "-NoProfile -WindowStyle Hidden -File `"$PWD\scripts\windows\start.ps1`""
Register-ScheduledTask -TaskName MacM4LocalAgent -Action $a -Trigger (New-ScheduledTaskTrigger -AtLogOn) -RunLevel Limited
```

## Tuning (`config\detected.env`, then restart)

| Key | Default | Notes |
| --- | --- | --- |
| `LOCAL_LONG_CTX` / `ROUTE_LONG_MAX` | 32768 | Keep equal. 65536 fits in memory but means ~5-10 min cold prefills. |
| `LOCAL_FAST_MAX` | 8192 | Non-Cline prompts up to this size use `local-fast` (thinking off). 0 disables the tier. |
| `LLAMACPP_THREADS` | 4 | Physical cores. Try 8 only if `status.ps1 -Smoke` gets faster. |
| `LLAMACPP_MTP_DRAFT` | 0 | Try 1 (MTP speculative decoding). It helped 1.1-1.3x on large GPUs; untested with experts on a laptop CPU. |
| `LLAMACPP_EXTRA_ARGS` | empty | For example `--moe-cache-mib 1024` (GPU cache for hot CPU experts) if VRAM has headroom, or `--fit off -ngl 99 --n-cpu-moe 40` for manual placement. |
| `LLAMACPP_KV_CACHE_TYPE` | q8_0 | f16 doubles the KV cache size, which is still small. |

Practical tips: stay plugged in, use the **Best performance** power mode,
and keep the screen docked. The GTX GPU is in the keyboard base, and
Windows blocks detaching while `llama-server` holds it.

## What is not ported

The Windows profile covers the serving path: llama.cpp, LiteLLM, the
router, claude-proxy, the cost ledger, and the dashboard. These Mac-only
pieces have no Windows equivalent yet: the `make` targets beyond what the
PowerShell scripts do, launchd/watchdog, `install-cline.sh`, the
bench/perf scripts, the MLX/TurboQuant turbo tiers, and the extra Ollama
tiers (`local-agent`, `local-coder-*`). The dashboard's Cline badge
metadata (`/api/macm4-models`) still describes the Mac Ollama tier. WSL2
is not supported by these scripts. Its default 50% memory cap and slow
`/mnt/c` mmap reads work against the engram-on-SSD design, so native
Windows is the supported path.
