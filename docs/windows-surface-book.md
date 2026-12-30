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

- **The engram table stays on SSD.** llama.cpp's `--lazy-mode on` reads
  table rows from the mmapped file per token. In a measured test this cut process RSS from
  14.7 GiB to 1.3 GiB at no decode cost. Keep the GGUF on the internal
  NVMe SSD.
- **Only 8 of 256 experts fire per token**, so leaving the experts in
  system RAM costs far less than it would for a dense model.

How the layers are placed depends on the GPU:

- **6 GB and up:** `llama-server`'s default `--fit` puts every layer on the
  GPU and spills experts to RAM.
- **4 GB (GTX 1650):** the launcher passes `--fit off --n-gpu-layers 99
  --n-cpu-moe 40 --ubatch-size 256`. `--fit` reserves 1 GiB of VRAM, which on
  this card would leave about half the layers on the CPU.

Do not add `-ot per_layer_token_embd=CPU`, which many Qwen4 guides include.
Any tensor override makes `--fit` abort, and llama.cpp then tries to load
all ~18.7 GB onto the GPU.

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

The Surface Book rows are **estimates**: nobody has published a run of this
model on a Surface Book 3. Run `status.ps1 -Smoke` and read
`.logs\llama-server.err.log` for real numbers. The other rows are published
measurements on similar hardware.

| Machine | Decode | Prefill |
| --- | --- | --- |
| Surface Book 3 13.5", GTX 1650 Max-Q (**estimate**) | ~8-14 tok/s | ~40-100 tok/s |
| Surface Book 3 15", GTX 1660 Ti Max-Q (**estimate**) | ~10-18 tok/s | ~50-120 tok/s |
| [Desktop GTX 1650, i7-8086K, UD-Q4_K_M](https://insiderllm.com/guides/qwen-4-35b-4gb-gpu-cpu-only/) (measured) | 17.4 tok/s | 114 tok/s |
| [GTX 1660 Super, Ryzen 5 5600, UD-Q4_K_M](https://localusecases.com/use-cases/a-local-coding-agent-on-qwen4-35b-a3b-with-a-6-gb-gtx-1660/) (measured) | 20-27 tok/s | not reported |

- **The CPU sets the limit.** The experts run on a 4-core, 15 W i7-1065G7,
  which reviewers measured at
  [~1.25 GHz](https://www.notebookcheck.net/Surface-Book-3-13-5-review-Microsoft-convertible-is-slowly-getting-old.477543.0.html)
  to [~1.9 GHz](https://laptopmedia.com/review/microsoft-surface-book-3-13-5-review-a-rarely-seen-abomination-that-deserves-your-attention/)
  under sustained load. That is why the estimates sit below the desktops.
- **Cold prompts are slow.** At 40-100 tok/s, 2K tokens take ~20-50 s and a
  25K-token Cline turn ~4-10 minutes. The prompt cache makes follow-up turns
  in the same conversation much cheaper.
- **Context: 32K configured, 8-16K comfortable.** Above `ROUTE_LONG_MAX`
  (32K) the router escalates to Claude, and the saturation guard escalates
  Cline tasks at ~25K. Below ~43 tok/s of prefill, a cold 32K prompt
  exceeds LiteLLM's 750 s `request_timeout` and falls back to Claude.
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
| `LOCAL_LONG_CTX` / `ROUTE_LONG_MAX` | 32768 | Keep equal. 16384 frees ~225 MiB of VRAM and keeps cold prompts under ~7 minutes. 65536 does not fit on 4 GB. |
| `LOCAL_FAST_MAX` | 8192 | Non-Cline prompts up to this size use `local-fast` (thinking off). 0 disables the tier. |
| `LLAMACPP_THREADS` | 4 | Physical cores. Try 8 only if `status.ps1 -Smoke` gets faster. |
| `LLAMACPP_MTP_DRAFT` | 0 | Leave at 0 on 4 GB: MTP speculative decoding needs ~900 MB more VRAM. On 6 GB, 1 is worth a try. |
| `LLAMACPP_EXTRA_ARGS` | empty | Added last, so it overrides the launcher's flags. See the 4 GB table below. On 6 GB, `--moe-cache-mib 1024` (GPU cache for hot experts) is worth a try; it does not fit on 4 GB. |
| `LLAMACPP_KV_CACHE_TYPE` | q8_0 | Leave as is on 4 GB. f16 adds ~375 MiB at 32K. |

### If a 4 GB GPU runs out of memory

Windows leaves about
[3,295 MiB free](https://github.com/ggml-org/llama.cpp/issues/29164) on a
GTX 1650 Max-Q. Close browsers and other apps that use the NVIDIA GPU first,
then step down this table. The numbers are llama.cpp's own estimates for
`UD-Q3_K_XL` with all experts in RAM.

| Setting in `detected.env` | GPU memory needed |
| --- | --- |
| Default (32K context, `--ubatch-size 256`) | 3,089 MiB |
| `LLAMACPP_EXTRA_ARGS="--ubatch-size 128"` (slower prefill) | 2,948 MiB |
| `LOCAL_LONG_CTX=16384` and `ROUTE_LONG_MAX=16384` | 2,864 MiB |
| llama.cpp's default `--ubatch-size 512` | 3,361 MiB, does not fit |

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
