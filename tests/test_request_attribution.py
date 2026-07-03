"""Tests for universal request attribution.

Every request must leave the pre-call hook with a route_reason. Direct
model calls (context janitor, IDE side-features, scripts) historically
landed in the `requests` ledger with an empty reason, making recurring
mystery traffic impossible to attribute (2026-07-02: unexplained
~1.7K-token local-long calls evicting the 103K KV prefix after every
Cline turn). Reason-less requests are labeled `direct:<model>`, enriched
with the `X-LLM-Intent` header when the caller self-identifies, else
with the User-Agent.
"""

from __future__ import annotations

import asyncio
from typing import Any

import router.route_by_size as rrs
from router.route_by_size import SizeBasedRouter, _attribute_request


def _router() -> SizeBasedRouter:
    r = SizeBasedRouter.__new__(SizeBasedRouter)
    r._register_active = lambda *a, **k: None  # type: ignore[attr-defined]
    return r


def _run(router: SizeBasedRouter, data: dict) -> dict:
    return asyncio.run(
        router.async_pre_call_hook(
            user_api_key_dict=None, cache=None, data=data, call_type="completion"
        )
    )


# ---- unit: _attribute_request -------------------------------------------------


def test_labels_direct_call_with_model() -> None:
    data: dict[str, Any] = {"model": "local-long", "messages": []}
    _attribute_request(data)
    assert data["metadata"]["route_reason"] == "direct:local-long"
    assert data["metadata"]["route_decision"] == "local-long"


def test_intent_header_wins_over_user_agent() -> None:
    data: dict[str, Any] = {
        "model": "claude-code",
        "proxy_server_request": {
            "headers": {
                "x-llm-intent": "context-janitor",
                "user-agent": "node",
            }
        },
    }
    _attribute_request(data)
    assert data["metadata"]["route_reason"] == (
        "intent:context-janitor | direct:claude-code"
    )


def test_user_agent_included_when_no_intent() -> None:
    data: dict[str, Any] = {
        "model": "local-long",
        "proxy_server_request": {"headers": {"user-agent": "SomeIDE/1.2.3"}},
    }
    _attribute_request(data)
    assert data["metadata"]["route_reason"] == "direct:local-long | ua=SomeIDE/1.2.3"


def test_existing_reason_never_overwritten() -> None:
    data: dict[str, Any] = {
        "model": "local-long",
        "metadata": {"route_reason": "cline-mode: cline+default: task=8 tok"},
        "proxy_server_request": {"headers": {"x-llm-intent": "context-janitor"}},
    }
    _attribute_request(data)
    assert data["metadata"]["route_reason"] == "cline-mode: cline+default: task=8 tok"


def test_tolerates_malformed_headers() -> None:
    data: dict[str, Any] = {
        "model": "local-long",
        "proxy_server_request": "garbage",
    }
    _attribute_request(data)
    assert data["metadata"]["route_reason"] == "direct:local-long"
    data2: dict[str, Any] = {
        "model": "local-long",
        "proxy_server_request": {"headers": "also-garbage"},
    }
    _attribute_request(data2)
    assert data2["metadata"]["route_reason"] == "direct:local-long"


def test_long_values_truncated() -> None:
    data: dict[str, Any] = {
        "model": "local-long",
        "proxy_server_request": {"headers": {"x-llm-intent": "x" * 200}},
    }
    _attribute_request(data)
    reason = data["metadata"]["route_reason"]
    assert reason.startswith("intent:" + "x" * 60 + " | ")


# ---- integration: every request leaves the hook labeled ------------------------


def test_direct_model_call_gets_reason_through_hook() -> None:
    data = {
        "model": "local-long",
        "messages": [{"role": "user", "content": "summarize this"}],
        "proxy_server_request": {"headers": {"user-agent": "MysteryCaller/0.1"}},
    }
    out = _run(_router(), data)
    assert out["metadata"]["route_reason"] == (
        "direct:local-long | ua=MysteryCaller/0.1"
    )


def test_hybrid_auto_keeps_routing_reason() -> None:
    data = {
        "model": "hybrid-auto",
        "messages": [{"role": "user", "content": "What is 2+2?"}],
        "proxy_server_request": {"headers": {"user-agent": "node"}},
    }
    out = _run(_router(), data)
    reason = out["metadata"]["route_reason"]
    assert "direct:" not in reason
    assert reason  # routing stamped its own label
