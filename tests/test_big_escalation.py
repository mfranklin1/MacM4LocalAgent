"""Tests for big-context escalation to the API-key tier.

The subscription tier throttles input-tokens-per-minute, so a ~100K+
prompt (saturation escalation or retry-rescue of a full-window turn)
never gets through -- claude-proxy loops on 429s until the client aborts
(observed 2026-07-02). When an API key is available, those requests
upgrade from claude-code (subscription haiku) to _BIG_ESCALATION_MODEL.
Small claude-code turns (complexity escalations, the janitor) stay on
the subscription tier.
"""

from __future__ import annotations

import asyncio
from typing import Any, Iterator

import pytest

import router.route_by_size as rrs
from router.route_by_size import (
    ROUTE_LONG_MAX,
    SizeBasedRouter,
    _note_dispatch,
    _task_fingerprint,
)

_CLINE_SYSTEM = "You are Cline, a highly skilled software engineer."
_SAT_LIMIT = int(ROUTE_LONG_MAX * 0.85)


def _big_tools() -> list[dict[str, Any]]:
    """A tools payload that crosses BOTH the saturation limit and the
    big-escalation token threshold. Sized against the larger of the two:
    CI runs `make detect`, whose small-runner hardware writes a small
    ROUTE_LONG_MAX -- a payload sized only off _SAT_LIMIT saturates but
    stays under _BIG_ESCALATION_TOKENS there, so the upgrade never fires
    (the exact way these tests first failed on CI)."""
    target = max(_SAT_LIMIT, rrs._BIG_ESCALATION_TOKENS) + 2000
    return [
        {
            "type": "function",
            "function": {
                "name": "t",
                "description": "d" * int(target * 3.6),
                "parameters": {},
            },
        }
    ]


def _cline_data(task: str, tools: list[dict[str, Any]] | None = None) -> dict[str, Any]:
    data: dict[str, Any] = {
        "model": "hybrid-auto",
        "messages": [
            {"role": "system", "content": _CLINE_SYSTEM},
            {"role": "user", "content": f"<task>\n{task}\n</task>"},
        ],
    }
    if tools is not None:
        data["tools"] = tools
    return data


def _router() -> SizeBasedRouter:
    r = SizeBasedRouter.__new__(SizeBasedRouter)
    r._register_active = lambda *a, **k: None  # type: ignore[attr-defined]
    return r


def _run(data: dict) -> dict:
    return asyncio.run(
        _router().async_pre_call_hook(
            user_api_key_dict=None, cache=None, data=data, call_type="completion"
        )
    )


@pytest.fixture(autouse=True)
def _clean_module_state(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    monkeypatch.setattr(rrs, "_TIKTOKEN_ENCODER", None)
    monkeypatch.setattr(rrs, "_TIKTOKEN_DISABLED", True)
    for store in (rrs._sticky_escalations, rrs._TASK_REAL_USAGE, rrs._TASK_LAST_DISPATCH):
        store.clear()
    yield
    for store in (rrs._sticky_escalations, rrs._TASK_REAL_USAGE, rrs._TASK_LAST_DISPATCH):
        store.clear()


def _with_api_key(monkeypatch: pytest.MonkeyPatch, available: bool) -> None:
    """Make _api_key_available deterministic. Prime the TTL cache the real
    implementation consults first (works even if the function reference
    is bound differently in some environments -- a plain setattr stub
    proved flaky on CI) AND stub the function as belt-and-braces."""
    import time as _time

    monkeypatch.setattr(
        rrs,
        "_apikey_health_cache",
        {"available": available, "expires_at": _time.monotonic() + 3600},
    )

    async def _stub() -> bool:
        return available

    monkeypatch.setattr(rrs, "_api_key_available", _stub)


def test_saturation_upgrades_to_apikey_model(monkeypatch: pytest.MonkeyPatch) -> None:
    _with_api_key(monkeypatch, True)
    out = _run(_cline_data("Add a comment to main.py", tools=_big_tools()))
    assert out["model"] == rrs._BIG_ESCALATION_MODEL
    reason = out["metadata"]["route_reason"]
    assert "saturation" in reason
    assert f"big-context->{rrs._BIG_ESCALATION_MODEL}(apikey)" in reason


def test_saturation_stays_subscription_without_key(monkeypatch: pytest.MonkeyPatch) -> None:
    _with_api_key(monkeypatch, False)
    out = _run(_cline_data("Add a comment to main.py", tools=_big_tools()))
    assert out["model"] == "claude-code"
    assert "big-context" not in out["metadata"]["route_reason"]


def test_retry_rescue_upgrades_to_apikey_model(monkeypatch: pytest.MonkeyPatch) -> None:
    _with_api_key(monkeypatch, True)
    task = "Add a comment to main.py"
    fp = _task_fingerprint(task)
    _note_dispatch(fp)  # two consecutive unanswered predecessors
    _note_dispatch(fp)
    out = _run(_cline_data(task, tools=_big_tools()))
    assert out["model"] == rrs._BIG_ESCALATION_MODEL
    reason = out["metadata"]["route_reason"]
    assert "retry-rescue" in reason
    assert "big-context->" in reason


def test_small_complexity_escalation_stays_subscription(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A small complex task escalates to claude-code and must NOT be
    upgraded -- the subscription tier serves small prompts fine, and
    burning API dollars on them defeats the stack's economics."""
    _with_api_key(monkeypatch, True)
    out = _run(_cline_data("Refactor the entire architecture across multiple files"))
    assert out["model"] == "claude-code"
    assert "big-context" not in out["metadata"]["route_reason"]


def test_user_escalation_choice_still_wins(monkeypatch: pytest.MonkeyPatch) -> None:
    """A per-request escalation header upgrade runs first; the model is
    no longer claude-code so the big-context block is a no-op."""
    _with_api_key(monkeypatch, True)
    data = _cline_data("Add a comment to main.py", tools=_big_tools())
    data["proxy_server_request"] = {"headers": {"x-claude-escalation-model": "opus"}}
    out = _run(data)
    assert out["model"] == rrs._ESCALATION_MODELS["opus"]
    assert "big-context" not in out["metadata"]["route_reason"]
