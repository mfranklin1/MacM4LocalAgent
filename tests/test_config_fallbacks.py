"""Config invariants for the fallback map in config/litellm-config.yaml.

Regression guard for the 2026-07-06 incident (cost.db rows 5383/5385):
claude-sonnet-5 / claude-opus-4-8 only receive big-context escalations
(>60k tokens) that exceed the local saturation ceiling. When two
ITPM-paced ~140k-input API-key requests timed out at claude-proxy, the
then-configured `claude-sonnet-5: ["local-long"]` fallback re-dispatched
a ~100k-token payload to the local Ollama GPU — a 6-minute cold prefill,
exactly what the saturation guard exists to prevent.

Invariants asserted here (against the TEMPLATE, never the rendered file):
  1. No big-context Claude tier (claude-sonnet-5, claude-opus-4-8, or the
     gpt- mirrors) may list a local model as a fallback target.
  2. claude-code -> local-long stays (subscription payloads are small).
  3. local-long -> claude-code stays (saturated local work escalates).
"""
from __future__ import annotations

import pathlib
import re

import yaml

REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
CONFIG_PATH = REPO_ROOT / "config" / "litellm-config.yaml"

# Tiers that ONLY receive big-context escalations exceeding the local
# saturation ceiling — a local fallback would dump an oversized prefill
# on the GPU.
BIG_CONTEXT_TIERS = (
    "claude-sonnet-5",
    "claude-opus-4-8",
    "gpt-claude-sonnet-5",
    "gpt-claude-opus-4-8",
)
LOCAL_TARGETS = ("local-long", "gpt-local-long", "local-fast")


def _load_fallbacks() -> dict[str, list[str]]:
    """Parse the fallbacks list from the config template.

    @@VAR@@ placeholders only appear in values and parse as plain
    strings, so yaml.safe_load normally works; if the template ever
    breaks YAML parsing, fall back to a regex scan of the fallbacks
    section so this guard never goes silent.
    """
    text = CONFIG_PATH.read_text(encoding="utf-8")
    try:
        cfg = yaml.safe_load(text)
        entries = cfg["router_settings"]["fallbacks"]
        merged: dict[str, list[str]] = {}
        for entry in entries:
            for source, targets in entry.items():
                merged.setdefault(source, []).extend(targets)
        return merged
    except Exception:
        # Regex fallback: lines like `- claude-code: ["local-long"]`
        # inside the fallbacks: block.
        section = text.split("fallbacks:", 1)[1]
        merged = {}
        for line in section.splitlines():
            stripped = line.strip()
            if stripped.startswith("#") or not stripped:
                continue
            m = re.match(r"-\s*([\w.-]+)\s*:\s*\[([^\]]*)\]", stripped)
            if m is None:
                if not stripped.startswith("-"):
                    break  # left the fallbacks list
                continue
            targets = [t.strip().strip("\"'") for t in m.group(2).split(",") if t.strip()]
            merged.setdefault(m.group(1), []).extend(targets)
        return merged


def test_template_exists() -> None:
    assert CONFIG_PATH.is_file(), f"missing {CONFIG_PATH}"


def test_big_context_tiers_have_no_local_fallback() -> None:
    fallbacks = _load_fallbacks()
    offenders = {
        tier: targets
        for tier, targets in fallbacks.items()
        if tier in BIG_CONTEXT_TIERS
        and any(t in LOCAL_TARGETS for t in targets)
    }
    assert not offenders, (
        f"Big-context Claude tiers must NEVER fall back to a local model "
        f"(they only receive >60k-token escalations that exceed the local "
        f"saturation ceiling; a local fallback re-dispatches an oversized "
        f"prefill to the GPU — 2026-07-06 incident). Offending entries: "
        f"{offenders}"
    )


def test_claude_code_still_falls_back_to_local_long() -> None:
    fallbacks = _load_fallbacks()
    assert fallbacks.get("claude-code") == ["local-long"], (
        "claude-code (subscription tier, small payloads) must keep its "
        "local-long fallback so 429s on the shared claude.ai quota "
        f"degrade locally. Got: {fallbacks.get('claude-code')}"
    )


def test_local_long_still_falls_back_to_claude_code() -> None:
    fallbacks = _load_fallbacks()
    assert fallbacks.get("local-long") == ["claude-code"], (
        "local-long must keep its claude-code fallback so saturated local "
        "work (cold prefill slower than request_timeout, Ollama restart) "
        f"escalates instead of 500ing. Got: {fallbacks.get('local-long')}"
    )
