# Routing

`hybrid-auto` is a virtual model registered with LiteLLM. Every request to it
goes through `SizeBasedRouter.async_pre_call_hook`, which rewrites
`data["model"]` to one of `local-fast`, `local-long`, or `claude-code`.

This page documents the rules and shows worked examples.

## Inputs the router uses

| Signal            | Source                                  | Notes                                       |
| ----------------- | --------------------------------------- | ------------------------------------------- |
| Estimated tokens  | `messages[*].content` + assistant `tool_calls` arguments + the top-level `tools` schema array | `chars / 3.6` heuristic, fast and good enough |
| Real prompt size  | `usage.prompt_tokens` reported by the previous response of the same task | Floors the estimate in the saturation guard (see below) |
| Complexity flag   | `router/complexity_classifier.py`       | Regex match on architectural / multi-file language |
| Explicit override | `[claude]` or `[local]` tag in prompt   | User wins                                   |

## Decision tree

```
                              ┌─────────────────┐
                              │ data["model"]   │
                              │  == hybrid-auto?│
                              └─────┬───────────┘
                            no      │ yes
                                    ▼
                           ┌─────────────────────┐
                           │ Estimate tokens (T) │
                           │ Classify complexity │
                           └─────┬───────────────┘
                                 │
            ┌────────────────────┼─────────────────────┐
            │                    │                     │
   prompt has [local]?   prompt has [claude]?   T > ROUTE_LONG_MAX (128k)?
            │ yes              │ yes                   │ yes
            ▼                  ▼                       ▼
       ┌──────────┐       ┌──────────┐           ┌──────────┐
       │local-fast│       │claude    │           │claude    │
       │(if T fits)│      │-code     │           │-code     │
       └──────────┘       └──────────┘           └──────────┘

  classifier flagged complex?  ──yes──►  claude-code

  T <= ROUTE_FAST_MAX (16k)?   ──yes──►  local-fast

  ROUTE_FAST_MAX < T <= ROUTE_LONG_MAX  ──►  local-long
```

`ROUTE_FAST_MAX` and `ROUTE_LONG_MAX` are emitted by `scripts/00-detect.sh`
based on installed RAM. On a 128 GB M5 Max they default to 16k and 128k.

## Worked examples

### 1. Tiny refactor

> **Prompt:** _Rename `getCwd` to `getCurrentWorkingDirectory` in this file._
>
> Tokens: ~30. Complexity: false.
>
> **Routed to:** `local-fast` → MLX, ~50ms first-token latency, $0.

### 2. Long-context summarization

> **Prompt:** _\<paste of a 60k-token codebase\> Summarize the data flow._
>
> Tokens: ~60,000. Complexity: false.
>
> **Routed to:** `local-long` → Ollama with TurboQuant. Stays on-device.

### 3. Architecture review

> **Prompt:** _Refactor the architecture across multiple files. Think
> step by step._
>
> Tokens: ~80. Complexity: true (matches both "Refactor.*architecture" and
> "multiple files").
>
> **Routed to:** `claude-code` even though the prompt is small, because the
> classifier expects deeper reasoning than the local model handles.

### 4. Forced local

> **Prompt:** _[local] Refactor the architecture across multiple files._
>
> The `[local]` tag wins; complexity heuristic is suppressed.
>
> **Routed to:** `local-fast` (since the prompt itself is short).

### 5. Forced cloud

> **Prompt:** _[claude] generate a hello-world script._
>
> The `[claude]` tag wins; size is irrelevant.
>
> **Routed to:** `claude-code`.

### 6. Beyond local capacity

> **Prompt:** _A 200,000-token monorepo dump. Find all dead code._
>
> Tokens > `ROUTE_LONG_MAX` (128k).
>
> **Routed to:** `claude-code`. Local-long would exceed even the `tq3`
> KV-cache budget for 80B models.

## Token estimation: why `chars / 3.6`?

It's deliberately cheap. We need an approximate token count *before* the
request goes out, and `tiktoken`-style encoders take 5–50ms per call. The
3.6 ratio is the empirical mean for English code + comments and was chosen
by sampling our own LiteLLM logs.

If you want exact counts, swap in `tiktoken` inside `_estimate_tokens` —
the rest of the routing logic stays the same.

### What gets counted

`_collect_text` walks `messages[*].content` (string bodies and `text`
parts) **and assistant `tool_calls` arguments** — for an agent harness the
arguments carry whole file bodies. `_estimate_request_tokens` additionally
counts the top-level `tools` definition array, which lives outside
`messages`: Cline resends its complete tool schema (~75K tokens) on every
call. Skipping those two was the 2026-07-02 incident — a 105K-token
request estimated as 21K sailed past every guard and died at local-long's
131K `num_ctx` wall in a 6-minute-per-attempt timeout loop.

## Context saturation & failover

Cline resends the full message history plus its tool schema every turn, so
a long-running task grows monotonically toward local-long's `num_ctx`
(131K). Crossing it forces an Ollama context shift, invalidates the prefix
KV cache, and turns the next prefill into a cold reprocess that cannot
finish inside any sane timeout. Five layers prevent that:

1. **Saturation guard (pre-dispatch).** `decide_tier_cline` escalates to
   `claude-code` when `max(full-request estimate, last real prompt size
   for this task)` exceeds `ROUTER_SATURATION_FRACTION` (default 0.85) of
   `ROUTE_LONG_MAX`. The real-size floor comes from `usage.prompt_tokens`
   of the task's previous response, recorded in `_record` — the estimator
   can only drift low, so ground truth wins. The decision is re-derived
   every turn (never sticky): when a Cline condense shrinks the reported
   size, the very next turn routes local again. `[local]`-tagged tasks are
   never escalated — the explicit opt-out accepts the risk.

2. **Retry rescue (pre-dispatch).** Local gets TWO attempts first: an
   attempt killed mid-prefill leaves its progress in Ollama's slot cache,
   so the client's silent retry resumes the prefix and a
   cold-but-under-ceiling context completes locally. After
   `ROUTER_RETRY_RESCUE_AFTER` (default 2) consecutive unanswered
   dispatches, the next one is rescued to Claude. Original rationale: Cline aborts an unanswered call
   client-side at ~300s and silently retries the identical payload.
   LiteLLM cannot cancel an upstream call that is still prefilling (no
   chunks flow, so the disconnect is only observed at first write), so
   the abandoned attempt keeps grinding Ollama's single cache slot while
   the retry queues behind it. The router ledgers every local Cline
   dispatch (`_note_dispatch`) and marks it answered in `_record`; a
   dispatch whose predecessor went unanswered inside the 15-minute
   window routes to `claude-code` (`cline+retry-rescue` reason). Local
   gets one full attempt per turn; a timed-out GPU request is never
   retried locally. Not sticky — the next completed turn returns the
   task to local. Kill switch: `ROUTER_RETRY_RESCUE=0`. `[local]` tags
   still win.

3. **`local-long → claude-code` fallback (post-failure).** Anything that
   still fails locally while the client is connected — an Ollama crash
   mid-task, a non-timeout 5xx — gets a Claude answer instead of a 500.
   `claude-code` is tool-native and 200K-window, so the request survives
   the hop. Mirrored for the `gpt-` aliases.

4. **Big-context escalations use the API-key tier.** The subscription
   throttles input-tokens-per-minute, so a ~100K+ saturation/rescue
   prompt loops on 429s inside claude-proxy until the client aborts.
   When claude-proxy reports an API key (`/health`), escalations tagged
   saturation/retry-rescue with an estimate ≥
   `ROUTER_BIG_ESCALATION_TOKENS` (60K) upgrade `claude-code` →
   `ROUTER_BIG_ESCALATION_MODEL` (claude-sonnet-5). Janitor calls and
   small escalations stay on the free subscription tier.

5. **`num_retries: 0` + `request_timeout: 330` (GPU protection).**
   Fallbacks replace retries: retrying a timed-out local call just
   burned the timeout twice before the client saw anything. And because
   Cline hangs up at ~300s, any request still open past ~310s is serving
   a disconnected client — 330 kills the zombie ~30s after the abort and
   frees the GPU for the (Claude-rescued) retry.

## Offline mode

When `OFFLINE=1` is set (real env or `config/detected.env`) or the
1.5s TCP probe to `api.anthropic.com:443` fails, the router never
returns a Claude tier — every branch that would have escalated is
rewritten to `local-long` and stamped with `route_reason="offline-downgrade: ..."`.
This applies uniformly to:

- `hybrid-auto` complexity / size escalations.
- Explicit `[claude]` / `[opus]` / `[sonnet]` / `[haiku]` tags
  (originally-requested tag preserved in the route reason).
- Cline tool-result failure rescues (Python tracebacks, Rust
  panics, JS stacks) on turn 2+.
- Direct `claude-*` model selections that never went through
  `decide_tier()` at all — caught by a chokepoint in
  `async_pre_call_hook`.

`OFFLINE_STRICT=1` flips the silent downgrade to a 503 for the
"explicit Claude" cases. Toggle with `make offline` / `make online`
/ `make offline-status`. Full runbook + Cline context-clearing
recipe in [offline-mode.md](offline-mode.md).

## Thinking mode (live reasoning trace)

After a request is routed to a tier, the pre-call hook can turn on a
**reasoning trace** so the harness (Cline) shows live "thinking" instead
of an empty indicator. This works for **both** tiers and is controlled by
`ROUTER_THINKING` (default **on**; set `ROUTER_THINKING=0` to disable).

| Tier | Mechanism | What the client receives |
| --- | --- | --- |
| local (Qwen3) | `/think` directive injected into the last user message | Qwen3 emits an inline `<think>…</think>` trace; the streaming hook re-routes it onto the `reasoning_content` delta channel |
| Claude | `thinking={"type":"adaptive"}` + `output_config.effort` added to the request (forces `temperature=1`, drops `top_p`/`top_k`, floors `max_tokens`) | Anthropic adaptive extended-thinking blocks, surfaced by LiteLLM as `reasoning_content` deltas |

### Local tier is gated on the *real* model, not the alias

`/think` is a Qwen3-Coder-Next feature. The hook only injects it when the
resolved tier is actually backed by a Qwen3 model, decided by
`_model_supports_think()`:

- `local-fast` → checks `MLX_LOCAL_DIR` / `MLX_REPO` for a `qwen3` signature.
- `local-long` → checks `OLLAMA_TAG` for `qwen3`.
- `local-agent` (llama3.1) and `local-coder-*` (qwen2.5) → **never** injected.

This avoids silently prepending the literal string `/think ` to a model
that has no such switch (which would corrupt the prompt) if
`MLX_LOCAL_DIR` is ever repointed to a non-Qwen3 model.

### Claude tier uses adaptive thinking (and skips Haiku)

Current Anthropic models (Opus 4.6+, Sonnet 4.6+, and Opus 4.7/4.8 where
it is the *only* mode) require **adaptive** thinking
(`thinking={"type":"adaptive"}` + an `output_config.effort` knob). The
legacy `{"type":"enabled","budget_tokens":N}` form returns a **400** on
Opus 4.7/4.8, so it is no longer used. Adaptive is **not** supported on
Haiku tiers, so the hook skips any model whose name contains `haiku`
(injecting it there would 400). `effort` defaults to `high` (Anthropic's
own default — "almost always thinks").

### max_tokens interaction

On a local `/think` turn the reasoning trace shares the `max_tokens`
budget with the answer, and the over-generation static guardrail has just
clamped that to ~6k. The hook therefore re-asserts a higher floor
(`ROUTER_THINKING_LOCAL_MAX`, default 12288) *after* the guardrail so the
trace can't truncate the response. For Claude, `max_tokens` is a hard cap
over thinking + visible answer, so it is floored at
`CLAUDE_THINKING_MAX_TOKENS_FLOOR` (8192) so a tiny inbound cap (Cline
sometimes sends 1) can't starve the trace.

### Tunables

| Env var | Default | Effect |
| --- | --- | --- |
| `ROUTER_THINKING` | `1` | Master switch for thinking mode (both tiers). |
| `ROUTER_THINKING_EFFORT` | `high` | Claude adaptive-thinking effort: `low`/`medium`/`high`/`xhigh`/`max` (unknown → default). |
| `ROUTER_THINKING_LOCAL_MAX` | `12288` | `max_tokens` floor for local `/think` turns. |
| `ROUTER_THINK_INJECTION` | `1` | Legacy: inject `/think` only on the explicit `[local]` tag when `ROUTER_THINKING` is off. |

Scope: this is wired for the **Cline → LiteLLM (:4000)** path. The
`claude_proxy` (:4002) path used by the Claude Code extension does not yet
relay `reasoning_content`.

## Modifying the rules

- **Move the boundaries:** edit `ROUTE_FAST_MAX` / `ROUTE_LONG_MAX` in
  `config/detected.env`. No code change needed.
- **Tighten the complexity classifier:** edit
  `router/complexity_classifier.py`. The regex list is the entire policy.
- **Add a new tier:** add a new entry under `model_list` in
  `config/litellm-config.yaml`, register it in the router's tier-mapping, and
  add it to the `decide_tier` function. See [contributing.md](contributing.md).

## Observability

Every routed request stores `route_reason` in `requests.route_reason`, so the
dashboard can show *why* a request landed where it did. The CLI `make report`
already groups by `tier`; for finer breakdowns query the DB directly:

```sql
SELECT route_reason, COUNT(*) AS n, AVG(latency_ms) AS avg_ms
  FROM requests
 GROUP BY route_reason
 ORDER BY n DESC;
```
