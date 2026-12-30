# Changelog

All notable changes to this project are documented here.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added
- **Windows / Surface Book 3 platform profile** (`config/profiles/surface-book-3.env`,
  `scripts/windows/*.ps1`, [docs](docs/windows-surface-book.md)): serves
  Qwen4-35B-A3B (Unsloth `UD-IQ4_XS` / `UD-Q3_K_XL` GGUF) from one
  llama.cpp CUDA `llama-server`, with the n-gram table read from SSD and
  experts spilled to RAM to fit 32 GB RAM + a 4-6 GB GPU.
- **`local-fast` tier** on llama.cpp profiles: same server, thinking off,
  for non-Cline prompts up to `LOCAL_FAST_MAX` tokens. `LOCAL_FAST_MAX`
  defaults to 0 (off), so Mac routing is unchanged.
- `scripts/render_litellm_config.py` replaces the `sed` render in
  `scripts/40-litellm.sh`. Its Mac output is byte-identical; on
  `LOCAL_BACKEND=llamacpp` it re-points the local tiers at `llama-server`.
- claude-proxy reads `~/.claude/.credentials.json` for subscription auth
  off macOS and skips the keychain call in API-key mode there.
- CI: a Linux job runs pytest and parse-checks the PowerShell scripts.
- CI: a Windows job installs, starts, queries and stops the stack under
  Windows PowerShell 5.1 with the default US text encoding.

### Fixed
- **Surface Book 3 profile could not install or start** (GTX 1650, 4 GB):
  - `install.ps1` failed its last step in Windows PowerShell 5.1, which
    strips double quotes from native-command arguments.
  - llama-server got a tensor override that makes `--fit` abort and load the
    whole model onto the GPU. The override is gone, and GPUs under 6 GB get
    explicit placement flags that fit in 4 GB.
  - `start.ps1` passed the whole command line as the executable path in
    Windows PowerShell 5.1.
  - LiteLLM crashed printing its banner when output was redirected under
    the cp1252 code page.
  - `docs/windows-surface-book.md` had a manual fallback and tuning tips that
    do not fit in 4 GB, and prefill estimates that were too high.
- **Big-context escalations upgrade to the API-key tier** — the Claude
  subscription throttles input-tokens-per-minute, so a ~100K+ prompt
  (saturation escalation or retry-rescue of a full-window turn) never got
  through: claude-proxy looped on 429s until the client aborted with
  "Model returned empty response" (observed 2026-07-02). When claude-proxy
  reports an API key, escalations tagged saturation/retry-rescue with an
  estimate ≥ `ROUTER_BIG_ESCALATION_TOKENS` (60K) upgrade to
  `ROUTER_BIG_ESCALATION_MODEL` (claude-sonnet-5). Small claude-code turns
  (janitor, complexity escalations) stay on the free subscription tier.
- **Local gets two attempts before retry-rescue** — an attempt killed
  mid-prefill leaves its progress in Ollama's slot cache, so the client's
  retry resumes the prefix and a cold-but-under-ceiling context (est ~83K)
  completes locally instead of being rescued to Claude on the first
  timeout. Rescue now fires after `ROUTER_RETRY_RESCUE_AFTER` (default 2)
  consecutive unanswered dispatches.
- **Every ledger row now carries a route_reason** — direct model calls
  (context janitor, IDE side-features, scripts) previously landed with an
  empty reason, making recurring mystery traffic unattributable (observed
  2026-07-02: unexplained ~1.7K-token local-long calls evicting the 103K
  KV prefix after every Cline turn). Reason-less requests are labeled
  `direct:<model>`, enriched with the `X-LLM-Intent` request header when
  the caller self-identifies (the Cline janitor sends `context-janitor`),
  else with the caller's User-Agent. `route_decision` is stamped too, so
  router-fallback annotation now covers direct calls.
- **Retry rescue: a timed-out local turn is answered by Claude, never
  retried locally** — Cline aborts an unanswered call at ~300s and
  silently retries the identical payload; the abandoned attempt kept
  grinding Ollama's single cache slot (LiteLLM can't cancel a request
  that is still prefilling) while the retry queued behind it, looping
  5-8 GPU-minutes per turn. The router now ledgers every local Cline
  dispatch, marks it answered on success, and routes a dispatch whose
  predecessor went unanswered (15-min window) to `claude-code`
  (`cline+retry-rescue` reason, kill switch `ROUTER_RETRY_RESCUE=0`,
  not sticky, `[local]` tag still wins).
- **GPU protection: `request_timeout` 480 → 330** — Cline hangs up at
  ~300s, so any request still open past ~310s is serving a disconnected
  client; 330 kills the zombie ~30s after the abort instead of letting
  it block the queue for 8 minutes.
- **Context-saturation guard actually fires now** — request sizing counts
  assistant `tool_calls` arguments (`_collect_text`) and the top-level
  `tools` definition array (`_estimate_request_tokens`). Cline resends its
  full tool schema (~75K tokens) every call, so the messages-only estimate
  undercounted a 105K-token request as 21K; the 85%-of-ceiling escalation
  never fired and local-long died at the 131K `num_ctx` wall in a
  6-minute-per-attempt timeout loop (observed 2026-07-02).
- **Real-usage floor** — the saturation guard floors the estimate with the
  latest `usage.prompt_tokens` the upstream reported for the same task
  (fed from `_record`), so estimator drift can never under-route twice.
- **`local-long → claude-code` fallback** — a local turn that still fails
  (cold-cache prefill slower than `request_timeout`, Ollama crash) gets a
  Claude answer instead of a 500 with "No fallback model group found".
  Mirrored as `gpt-local-long → gpt-claude-code`.
- **Ghost rows in the dashboard Active panel** — `_flush_active` sweeps
  TTL-expired in-flight entries; failure paths that skip both LiteLLM
  hooks (timeout-then-exhausted-fallback) left rows in `active.json` until
  the next proxy restart.

### Changed
- **Saturation escalation is re-derived per turn** instead of
  sticky-pinned for 30 minutes: after a Cline condense shrinks the
  context back under the local ceiling, the next turn routes local again.
  Bounce-back is prevented by the real-usage floor, not by pinning.
- `router_settings.num_retries` 1 → 0 — fallbacks are the recovery path;
  retrying a timed-out local call burned the full timeout twice before
  the client saw an error.
- `litellm_settings.request_timeout` 360 → 480 so a legitimate cold-cache
  prefill (~100K context after an Ollama restart) can finish before the
  fallback fires. See
  [docs/routing.md](docs/routing.md#context-saturation--failover).

### Added
- **Thinking mode** — the router now streams a live reasoning trace into
  the harness (Cline) for both tiers instead of an empty "thinking" tag.
  Local Qwen3 turns get `/think` injected and their inline `<think>…</think>`
  trace is re-routed onto the `reasoning_content` delta channel by a new
  `async_post_call_streaming_iterator_hook`; Claude turns get Anthropic
  **adaptive** extended thinking enabled (`thinking={"type":"adaptive"}` +
  `output_config.effort` + `temperature=1`, `max_tokens` floor). Adaptive
  replaces the legacy `{"type":"enabled","budget_tokens":N}` form, which
  returns a 400 on Opus 4.7/4.8; Haiku tiers (no adaptive support) are
  skipped. `/think` is gated on the resolved model actually being Qwen3
  (`_model_supports_think()` reads `MLX_LOCAL_DIR`/`MLX_REPO` and
  `OLLAMA_TAG`), so `local-agent` (llama3.1) and `local-coder-*` (qwen2.5)
  are never mis-injected. New env vars: `ROUTER_THINKING` (default on),
  `ROUTER_THINKING_EFFORT` (`high`), `ROUTER_THINKING_LOCAL_MAX` (12288).
  Wired for the Cline → LiteLLM path; see
  [docs/routing.md](docs/routing.md#thinking-mode-live-reasoning-trace).
- `docs/RUNBOOK-cursor-setup.md` — first-time install runbook with the
  concrete values from the install (master key, ports, model status,
  troubleshooting).
- `scripts/run_litellm.py` — thin Python launcher that imports and runs
  `litellm.run_server`. Replaces the venv `litellm` console script in the
  launchd plist; the wrapper script triggers a TCC `pyvenv.cfg` permission
  error on macOS due to `com.apple.provenance` xattrs.
- `make finalize` target — re-renders the launchd plists with the
  post-download `MLX_LOCAL_DIR` value and (re)starts all services. Use
  this once both background model downloads finish.
- `scripts/40-litellm.sh` now drops `config/router` and `config/cost`
  symlinks so LiteLLM's `get_instance_fn` (which resolves modules
  relative to the config file's directory when `config_file_path` is
  set) can import the router callback.
- `scripts/30-mlx.sh` learned `MLX_PREFER_NEXT=0` to skip the unstable
  Qwen3-Coder-Next Xet-CAS repos, plus a watchdog that aborts a download
  after `STALL_WINDOW` seconds of no progress.
- `scripts/20-ollama.sh` retries each candidate up to `PULL_RETRIES`
  times before falling through, so a single TCP reset doesn't disqualify
  a model tag.

### Changed
- `scripts/00-detect.sh` now picks `qwen3-coder-next:q8_0` /
  `qwen3-coder-next:q4_K_M` (the actual Ollama tag names) instead of
  the made-up `:80b-q8` / `:80b-q4`.
- `scripts/30-mlx.sh` now enables `hf_transfer` for parallel-chunked
  downloads and falls back through Qwen3-Coder-30B-A3B and
  Qwen2.5-Coder-32B repos when the 80B repo is rate-limited.
- LiteLLM YAML now references `proxy_handler_instance` (a module-level
  instance) for both `callbacks` and `success_callback`, instead of the
  bare class. LiteLLM 1.50+ requires an instance for the post-call hooks
  introduced in `CustomLogger`.
- `launchd/com.local.litellm.plist` invokes
  `python scripts/run_litellm.py` instead of the venv console script,
  to side-step macOS provenance / TCC errors.
- `router/route_by_size.py::SizeBasedRouter` now subclasses
  `litellm.integrations.custom_logger.CustomLogger`, inheriting no-op
  implementations of `async_post_call_success_hook` etc.
- `tests/test_scripts.sh` skips `*.rendered.plist` files when checking
  for `@@REPO_ROOT@@` placeholders.

### Fixed
- LiteLLM service crashing on launchd start with
  `PermissionError: ... pyvenv.cfg`. Caused by `com.apple.provenance`
  xattrs that can't be removed without disabling SIP. Worked around by
  invoking the resolved `python` symlink directly.
- LiteLLM proxy returning HTTP 500
  `CustomLogger.async_post_call_success_hook() missing 1 required
  positional argument: 'self'` when `hybrid-auto` was used. Caused by
  YAML registering the class instead of an instance.
- Misleading `OLLAMA_TAG` in `config/detected.env` for high-RAM tier.

---

## [0.1.0] — 2026-04-27

The first usable release. Hybrid local + Claude coding setup with cost
tracking, an A/B comparator and a local dashboard.

### Added

#### Installer & orchestration
- `Makefile` with 16 targets: `help`, `detect`, `install`, `start`, `stop`,
  `restart`, `status`, `dashboard`, `verify`, `report`, `compare`, `clean`,
  `nuke`, `test`, `test-py`, `test-sh`, `lint`.
- `install.sh` thin wrapper for `make install`.
- `scripts/00-detect.sh` — chip / RAM / GPU / disk scan, picks quant tier,
  emits `config/detected.env`.
- `scripts/10-brew.sh` — idempotent brew installs (ollama, jq, sqlite, uv,
  llama.cpp).
- `scripts/20-ollama.sh` — Ollama + TurboQuant `tq3` env, optional
  `OLLAMA_FROM_SOURCE=1` rebuild, model pull with fallbacks.
- `scripts/30-mlx.sh` — `uv venv`, mlx-lm install, MLX model download.
- `scripts/40-litellm.sh` — LiteLLM proxy install + config render.
- `scripts/50-cursor.sh` — Cursor IDE setup checklist + `.cursor/rules/`
  drop.
- `scripts/60-dashboard.sh` — dashboard deps + launchd plist rendering.
- `scripts/90-verify.sh` — health probes + smoke matrix + KV cache
  assertion.

#### Routing & proxy
- `config/litellm-config.yaml` template with three tiers
  (`local-fast`, `local-long`, `claude-code`) and the `hybrid-auto` alias.
- `router/route_by_size.py` — LiteLLM `CustomLogger`/router with
  `async_pre_call_hook` that estimates tokens, classifies complexity, and
  rewrites `hybrid-auto` to a concrete tier. `log_success_event` records
  every call (including shadow Claude cost) into SQLite.
- `router/complexity_classifier.py` — regex heuristics for
  architectural / multi-file / deep-reasoning prompts plus `[claude]`
  and `[local]` overrides.

#### Cost tracking
- `cost/schema.sql` — `requests` and `comparisons` tables.
- `cost/ingest.py` — connect, schema bootstrap, `shadow_cost`,
  `record_request`, `record_comparison`.
- `cost/savings.py` — `summarize(days)` and CLI (`make report`,
  `--json`).

#### A/B comparator
- `compare/ab.py` — fan-out the same prompt to `local-long` and
  `claude-code`, persist outputs, latency, token counts and a simple
  judge score.

#### Dashboard
- `dashboard/app.py` — FastAPI app on port 4001 with HTMX-polled stats,
  routing pie chart, A/B compare form and side-by-side compare detail.
- Templates: `_layout.html`, `index.html`, `_stats.html`,
  `compare_index.html`, `compare_one.html`.
- `dashboard/static/style.css`.

#### Service management
- `launchd/com.local.{ollama,mlx,litellm,dashboard}.plist` templates.
- Renderer in `scripts/60-dashboard.sh` substitutes `@@REPO_ROOT@@` and
  `@@MLX_LOCAL_DIR@@` into `*.rendered.plist`.

#### Tests
- `tests/conftest.py` — `tmp_db` fixture isolating each test from the
  real `cost/cost.db`.
- `tests/test_router.py` — token estimator, complexity classifier,
  `decide_tier`, `async_pre_call_hook`, `log_success_event`.
- `tests/test_cost.py` — schema bootstrap, ingest, `summarize`
  windows, CLI JSON + human output.
- `tests/test_compare.py` — judge score edge cases, `_call` happy/error
  paths, `run` end-to-end with mocked HTTP.
- `tests/test_dashboard.py` — `TestClient` over every route.
- `tests/test_integration.py` — end-to-end: router → DB → savings →
  dashboard.
- `tests/test_detect.sh` — runs `00-detect.sh` and asserts every
  required env key.
- `tests/test_scripts.sh` — `bash -n`, strict-mode check, plist
  validation, Makefile target presence.
- `tests/run.sh` — orchestrator. `make test` is a thin wrapper.

#### Documentation
- Top-level `README.md` with badges, common-task table, architecture
  overview and pointers into `docs/`.
- `docs/architecture.md`, `docs/routing.md`, `docs/cost-model.md`,
  `docs/operations.md`, `docs/cursor-integration.md`, `docs/testing.md`,
  `docs/troubleshooting.md`, `docs/faq.md`, `docs/contributing.md`,
  `docs/security.md`.
- `.cursor/rules/hybrid-routing.mdc` describing the tier strategy for
  Cursor's in-IDE agent.

### Notes
- Targets Apple Silicon (M4 / M5 Max). Other platforms are not supported
  by the installer; the Python pieces are portable.
- Cursor's Agent mode does not yet honour custom OpenAI providers for all
  features. Chat / inline edits work fully through the proxy.

[Unreleased]: https://example.com/compare/v0.1.0...HEAD
[0.1.0]:      https://example.com/releases/tag/v0.1.0
