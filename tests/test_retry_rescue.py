"""Tests for retry-rescue routing.

Cline aborts an unanswered API call client-side (~300s) and silently
retries the identical payload. LiteLLM cannot cancel a request that is
still prefilling (no chunks flow, so the client disconnect is only seen
at first write), so the abandoned attempt keeps grinding Ollama's single
cache slot while the retry queues behind it -- a repeating 5-8-GPU-minute
loop per turn, observed 2026-07-02. The rescue rule: a Cline dispatch
whose task has a prior UNANSWERED dispatch inside the window routes to
claude-code instead of re-entering the same wall.
"""

from __future__ import annotations

import pathlib
import time
from typing import Any, Iterator

import pytest

import router.route_by_size as rrs
from router.route_by_size import (
    SizeBasedRouter,
    _note_completion,
    _note_dispatch,
    _should_retry_rescue,
    _task_fingerprint,
    decide_tier_cline,
)

_CLINE_SYSTEM = "You are Cline, a highly skilled software engineer."


def _cline_msgs(task: str) -> list[dict[str, Any]]:
    return [
        {"role": "system", "content": _CLINE_SYSTEM},
        {"role": "user", "content": f"<task>\n{task}\n</task>"},
    ]


@pytest.fixture(autouse=True)
def _clean_module_state(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    monkeypatch.setattr(rrs, "_TIKTOKEN_ENCODER", None)
    monkeypatch.setattr(rrs, "_TIKTOKEN_DISABLED", True)
    for store in (
        rrs._sticky_escalations,
        rrs._TASK_REAL_USAGE,
        rrs._TASK_LAST_DISPATCH,
    ):
        store.clear()
    yield
    for store in (
        rrs._sticky_escalations,
        rrs._TASK_REAL_USAGE,
        rrs._TASK_LAST_DISPATCH,
    ):
        store.clear()


# ---- ledger helpers ----------------------------------------------------------


def test_dispatch_then_completion_roundtrip() -> None:
    _note_dispatch("fp-a")
    # One unanswered dispatch: local deserves a second attempt (the
    # killed attempt's prefill survives in Ollama's slot cache).
    assert _should_retry_rescue("fp-a") is False
    _note_dispatch("fp-a")
    assert _should_retry_rescue("fp-a") is True
    _note_completion("fp-a")
    assert _should_retry_rescue("fp-a") is False


def test_should_retry_rescue_unknown_or_empty_task() -> None:
    assert _should_retry_rescue("never-dispatched") is False
    assert _should_retry_rescue(None) is False
    _note_dispatch(None)  # no-op, no crash
    _note_completion("never-dispatched")  # no-op, no crash


def test_should_retry_rescue_expires_after_window() -> None:
    stale = time.time() - rrs._RETRY_RESCUE_WINDOW_SECONDS - 5
    rrs._TASK_LAST_DISPATCH["fp-old"] = (stale, False, 5)
    assert _should_retry_rescue("fp-old") is False


def test_note_dispatch_sweeps_expired_entries() -> None:
    stale = time.time() - rrs._RETRY_RESCUE_WINDOW_SECONDS - 5
    rrs._TASK_LAST_DISPATCH["fp-old"] = (stale, False, 5)
    _note_dispatch("fp-new")
    assert "fp-old" not in rrs._TASK_LAST_DISPATCH


def test_kill_switch_disables_rescue(monkeypatch: pytest.MonkeyPatch) -> None:
    _note_dispatch("fp-b")
    _note_dispatch("fp-b")
    monkeypatch.setenv("ROUTER_RETRY_RESCUE", "0")
    assert _should_retry_rescue("fp-b") is False


# ---- decide_tier_cline integration -------------------------------------------


def test_retry_of_unanswered_dispatch_routes_to_claude() -> None:
    task = "Add a comment to main.py"
    msgs = _cline_msgs(task)

    model, reason, _ = decide_tier_cline(msgs)
    assert model == "local-long"  # attempt 1: local gets its fair shot

    # Attempt 2 (client retried): STILL local -- the killed attempt's
    # prefill survives in the slot cache, so the retry resumes it.
    model, reason, _ = decide_tier_cline(msgs)
    assert model == "local-long", reason

    # Attempt 3 (two consecutive unanswered): rescue to Claude.
    model, reason, _ = decide_tier_cline(msgs)
    assert model == "claude-code"
    assert "retry-rescue" in reason


def test_completed_turn_keeps_next_turn_local() -> None:
    task = "Add a comment to main.py"
    msgs = _cline_msgs(task)
    fingerprint = _task_fingerprint(task)

    model, _, _ = decide_tier_cline(msgs)
    assert model == "local-long"
    _note_completion(fingerprint)  # what _record does on success

    model, reason, _ = decide_tier_cline(msgs)
    assert model == "local-long", reason


def test_rescue_is_not_sticky() -> None:
    """After a rescued turn completes, the following turn returns local."""
    task = "Add a comment to main.py"
    msgs = _cline_msgs(task)
    fingerprint = _task_fingerprint(task)

    decide_tier_cline(msgs)  # attempt 1: local, unanswered
    decide_tier_cline(msgs)  # attempt 2: local second chance, unanswered
    model, _, _ = decide_tier_cline(msgs)  # attempt 3: rescued
    assert model == "claude-code"
    _note_completion(fingerprint)  # the Claude answer lands

    model, reason, _ = decide_tier_cline(msgs)
    assert model == "local-long", reason


def test_local_tag_beats_rescue() -> None:
    """The explicit [local] opt-out wins over everything, including a
    pending rescue -- the user deliberately accepts local-stack risk."""
    task = "[local] Add a comment to main.py"
    msgs = _cline_msgs(task)

    decide_tier_cline(msgs)  # unanswered dispatch
    decide_tier_cline(msgs)  # second unanswered dispatch
    model, reason, _ = decide_tier_cline(msgs)
    assert model == "local-long"
    assert "[local]" in reason


# ---- _record marks completion --------------------------------------------------


def test_record_marks_dispatch_completed(
    tmp_db: pathlib.Path, tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(rrs, "ACTIVE_PATH", tmp_path / "active.json", raising=True)
    router = SizeBasedRouter()
    _note_dispatch("fp1234567890abcd")
    kwargs = {
        "model": "ollama_chat/qwen3-coder-next:q4",
        "litellm_params": {
            "metadata": {"task_id": "fp1234567890abcd", "route_reason": "cline-mode: x"}
        },
    }
    response = {"usage": {"prompt_tokens": 1000, "completion_tokens": 5}}
    router._record(kwargs, response, 0.0, 1.0)
    assert _should_retry_rescue("fp1234567890abcd") is False
