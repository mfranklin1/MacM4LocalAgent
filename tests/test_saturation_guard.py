"""Tests for the context-saturation guard's sizing sources.

The 2026-07-02 incident: Cline's `tools` schema array (~75K tokens,
resent on every call) and assistant `tool_calls` arguments were invisible
to the messages-only estimator, so a 105K-token request was estimated at
21K, the 85%-of-ceiling saturation guard never fired, and local-long died
in a timeout loop at the 131K num_ctx wall. These tests pin the three
fixes:

  1. `_collect_text` counts assistant `tool_calls` arguments.
  2. `_estimate_request_tokens` counts the top-level `tools` array.
  3. The saturation guard floors the estimate with the latest
     upstream-reported prompt_tokens for the task (`_note_real_usage` /
     `_last_real_usage`), fed from `_record`, and re-evaluates per turn
     (no sticky) so a condense returns the task to the local tier.
"""

from __future__ import annotations

import json
import pathlib
import time
from typing import Any, Iterator

import pytest

import router.route_by_size as rrs
from router.route_by_size import (
    ACTIVE_TTL_SEC,
    ROUTE_LONG_MAX,
    SizeBasedRouter,
    _collect_text,
    _estimate_request_tokens,
    _heuristic_tokens_from_chars,
    _last_real_usage,
    _note_real_usage,
    _task_fingerprint,
    decide_tier_cline,
)

_CLINE_SYSTEM = "You are Cline, a highly skilled software engineer."

# The saturation limit the guard derives (85% of ROUTE_LONG_MAX by default).
_SAT_LIMIT = int(ROUTE_LONG_MAX * 0.76)  # keep in sync with ROUTER_SATURATION_FRACTION default


def _chars_for_tokens(tokens: int) -> int:
    """Char count whose chars/3.6 heuristic estimate exceeds `tokens`."""
    return int(tokens * 3.6) + 40


def _cline_msgs(task: str, *extra: dict[str, Any]) -> list[dict[str, Any]]:
    base: list[dict[str, Any]] = [
        {"role": "system", "content": _CLINE_SYSTEM},
        {"role": "user", "content": f"<task>\n{task}\n</task>"},
    ]
    base.extend(extra)
    return base


@pytest.fixture(autouse=True)
def _clean_module_state(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    """Sticky escalations and the real-usage map are module-level state;
    clear both around every test. Force the heuristic estimator so a
    near-boundary payload doesn't take the tiktoken path and change
    counts under us."""
    monkeypatch.setattr(rrs, "_TIKTOKEN_ENCODER", None)
    monkeypatch.setattr(rrs, "_TIKTOKEN_DISABLED", True)
    rrs._sticky_escalations.clear()
    rrs._TASK_REAL_USAGE.clear()
    rrs._TASK_LAST_DISPATCH.clear()
    yield
    rrs._sticky_escalations.clear()
    rrs._TASK_REAL_USAGE.clear()
    rrs._TASK_LAST_DISPATCH.clear()


# ---- _collect_text: tool_calls arguments -----------------------------------


def test_collect_text_counts_tool_call_arguments() -> None:
    args = json.dumps({"path": "main.py", "content": "x" * 500})
    msgs = [
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {
                    "id": "call_1",
                    "type": "function",
                    "function": {"name": "write_file", "arguments": args},
                }
            ],
        }
    ]
    total_chars, flat = _collect_text(msgs)
    assert total_chars >= len(args)
    assert args in flat


def test_collect_text_tolerates_malformed_tool_calls() -> None:
    msgs = [
        {"role": "assistant", "content": "ok", "tool_calls": "not-a-list"},
        {"role": "assistant", "content": "ok", "tool_calls": [None, {}, {"function": "nope"}]},
        {"role": "assistant", "content": "ok", "tool_calls": [{"function": {"arguments": 42}}]},
    ]
    total_chars, _ = _collect_text(msgs)
    assert total_chars == len("ok") * 3


# ---- _estimate_request_tokens: tools schema array ---------------------------


def test_estimate_request_tokens_includes_tools_schema() -> None:
    msgs = [{"role": "user", "content": "hi"}]
    tools = [
        {
            "type": "function",
            "function": {
                "name": "read_file",
                "description": "d" * 2000,
                "parameters": {"type": "object", "properties": {}},
            },
        }
    ]
    with_tools = _estimate_request_tokens({"messages": msgs, "tools": tools})
    without_tools = _estimate_request_tokens({"messages": msgs})
    assert without_tools == rrs._estimate_tokens(msgs)
    assert with_tools >= without_tools + _heuristic_tokens_from_chars(
        len(json.dumps(tools))
    ) - 1


def test_estimate_request_tokens_handles_degenerate_inputs() -> None:
    assert _estimate_request_tokens(None) == 0
    assert _estimate_request_tokens({}) == 0
    # Non-list / empty tools are ignored, not crashed on.
    assert _estimate_request_tokens({"messages": [], "tools": "x"}) == 0
    assert _estimate_request_tokens({"messages": [], "tools": []}) == 0


# ---- real-usage feedback map -------------------------------------------------


def test_note_and_last_real_usage_roundtrip() -> None:
    _note_real_usage("task-a", 90000)
    assert _last_real_usage("task-a") == 90000
    # Latest wins (a condense SHRINKS the next reported size).
    _note_real_usage("task-a", 12000)
    assert _last_real_usage("task-a") == 12000


def test_note_real_usage_ignores_empty_and_zero() -> None:
    _note_real_usage(None, 500)
    _note_real_usage("", 500)
    _note_real_usage("task-b", 0)
    assert _last_real_usage("task-b") == 0
    assert _last_real_usage(None) == 0


def test_last_real_usage_expires_after_ttl() -> None:
    stale_ts = time.time() - rrs._TASK_REAL_USAGE_TTL_SECONDS - 5
    rrs._TASK_REAL_USAGE["task-c"] = (stale_ts, 90000)
    assert _last_real_usage("task-c") == 0
    assert "task-c" not in rrs._TASK_REAL_USAGE


# ---- saturation guard --------------------------------------------------------


def test_saturation_fires_on_tools_heavy_request() -> None:
    """Small conversation + huge tools schema must escalate: the tools
    array alone can carry the request past the local ceiling."""
    task = "Add a comment to main.py"
    msgs = _cline_msgs(task)
    tools = [
        {
            "type": "function",
            "function": {
                "name": "t",
                "description": "d" * _chars_for_tokens(_SAT_LIMIT),
                "parameters": {},
            },
        }
    ]
    model, reason, _ = decide_tier_cline(msgs, {"messages": msgs, "tools": tools})
    assert model == "claude-code"
    assert "saturation" in reason


def test_saturation_fires_on_real_usage_floor() -> None:
    """A tiny estimate must not mask a task whose upstream already
    reported a prompt size over the limit."""
    task = "Add a comment to main.py"
    msgs = _cline_msgs(task)
    _note_real_usage(_task_fingerprint(task), _SAT_LIMIT + 1000)
    model, reason, _ = decide_tier_cline(msgs, {"messages": msgs})
    assert model == "claude-code"
    assert "saturation" in reason
    assert f"real_last={_SAT_LIMIT + 1000}" in reason


def test_saturation_clears_after_condense_no_sticky() -> None:
    """After a condense shrinks the reported prompt size, the very next
    turn must return to local-long -- saturation is re-derived per turn,
    never sticky-pinned."""
    task = "Add a comment to main.py"
    msgs = _cline_msgs(task)
    fingerprint = _task_fingerprint(task)

    _note_real_usage(fingerprint, _SAT_LIMIT + 1000)
    model, _, _ = decide_tier_cline(msgs, {"messages": msgs})
    assert model == "claude-code"

    _note_real_usage(fingerprint, 9000)  # condense happened
    model, reason, _ = decide_tier_cline(msgs, {"messages": msgs})
    assert model == "local-long", reason


def test_saturation_uses_messages_only_without_request_data() -> None:
    """Back-compat: callers that don't pass request_data still get the
    messages-based saturation check."""
    task = "Add a comment to main.py"
    filler = {"role": "user", "content": "y" * _chars_for_tokens(_SAT_LIMIT)}
    msgs = _cline_msgs(task, filler)
    model, reason, _ = decide_tier_cline(msgs)
    assert model == "claude-code"
    assert "saturation" in reason


def test_under_limit_stays_local() -> None:
    task = "Add a comment to main.py"
    msgs = _cline_msgs(task)
    model, reason, _ = decide_tier_cline(msgs, {"messages": msgs, "tools": []})
    assert model == "local-long"
    assert "default" in reason


# ---- _record feeds the map ---------------------------------------------------


def test_record_feeds_real_usage(tmp_db: pathlib.Path, tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(rrs, "ACTIVE_PATH", tmp_path / "active.json", raising=True)
    router = SizeBasedRouter()
    kwargs = {
        "model": "ollama_chat/qwen3-coder-next:q4",
        "litellm_params": {
            "metadata": {"task_id": "fp12345678901234", "route_reason": "cline-mode: x"}
        },
    }
    response = {"usage": {"prompt_tokens": 104484, "completion_tokens": 113}}
    router._record(kwargs, response, 0.0, 1.0)
    assert _last_real_usage("fp12345678901234") == 104484


# ---- active.json TTL sweep ---------------------------------------------------


def test_flush_active_sweeps_expired_entries(tmp_db: pathlib.Path, tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The dashboard reads ACTIVE_PATH directly, so _flush_active itself
    must sweep TTL-expired entries -- a failure path that skips both
    hooks would otherwise leave ghost rows until the next restart."""
    active_path = tmp_path / "active.json"
    monkeypatch.setattr(rrs, "ACTIVE_PATH", active_path, raising=True)
    router = SizeBasedRouter()
    now = time.time()
    with router._active_lock:
        router._active["ghost"] = {"started": now - ACTIVE_TTL_SEC - 60, "model": "local-long"}
        router._active["live"] = {"started": now, "model": "local-long"}
    router._flush_active()
    payload = json.loads(active_path.read_text())
    call_ids = {row["call_id"] for row in payload}
    assert call_ids == {"live"}
    assert "ghost" not in router._active
