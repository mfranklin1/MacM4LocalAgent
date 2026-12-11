#!/usr/bin/env python3
"""Render config/litellm-config.rendered.yaml from the template + detected.env.

Cross-platform replacement for the `sed` call that scripts/40-litellm.sh
used to run, so the macOS installer and the Windows installer
(scripts/windows/install.ps1) produce the config the same way.

LOCAL_BACKEND=ollama (default; the Apple Silicon profile)
    Plain @@PLACEHOLDER@@ substitution. Output is identical to the old
    `sed` rendering.

LOCAL_BACKEND=llamacpp (e.g. the Surface Book 3 profile)
    After substitution, the local tiers are re-pointed at the single
    llama-server process (OpenAI-compatible, /v1) and a `local-fast` tier
    is added that talks to the same server with thinking disabled. Tiers
    that only exist as separate Ollama pulls on the Mac (local-agent,
    local-coder-*, the MLX turbo tiers) are dropped, because nothing
    serves them on this profile.
"""
from __future__ import annotations

import argparse
import copy
import os
import pathlib
import sys
from collections.abc import Mapping
from typing import Any

REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
TEMPLATE = REPO_ROOT / "config" / "litellm-config.yaml"
DETECTED_ENV = REPO_ROOT / "config" / "detected.env"
RENDERED = REPO_ROOT / "config" / "litellm-config.rendered.yaml"

sys.path.insert(0, str(REPO_ROOT))
from router.llamacpp_backend import DEFAULT_MODEL_ID, DEFAULT_PORT, read_env_file  # noqa: E402

# Local tiers that the llamacpp profile re-points at llama-server, mapped
# to whether they run with Qwen4 thinking enabled.
_LLAMACPP_LONG_ALIASES = ("local-long", "gpt-local-long")
_LLAMACPP_ROUTER_ALIASES = ("hybrid-auto", "gpt-hybrid-auto")
_LLAMACPP_FAST_ALIASES = ("local-fast", "gpt-local-fast")


def build_env(file_env: Mapping[str, str], os_env: Mapping[str, str]) -> dict[str, str]:
    """Process env overlaid by detected.env, matching the old
    `source detected.env` semantics of scripts/40-litellm.sh."""
    env = dict(os_env)
    env.update(file_env)
    if not env.get("TURBO_MODEL_LOCAL_DIR"):
        home = env.get("HOME") or str(pathlib.Path.home())
        env["TURBO_MODEL_LOCAL_DIR"] = (
            f"{home}/Documents/GitHub/MacM4LocalAgent/models/"
            "mlx-community_Qwen2.5-Coder-32B-Instruct-4bit"
        )
    return env


def substitute(template: str, env: Mapping[str, str]) -> str:
    backend = env.get("LOCAL_BACKEND", "ollama")
    required = ["LOCAL_LONG_CTX"] if backend == "llamacpp" else ["OLLAMA_TAG", "LOCAL_LONG_CTX", "OLLAMA_PORT"]
    missing = [k for k in required if not env.get(k)]
    if missing:
        raise SystemExit(f"{', '.join(missing)} missing from detected.env; rerun detect")
    values = {
        # Placeholders below only survive in entries the llamacpp profile
        # rewrites or drops, so harmless defaults are fine there.
        "OLLAMA_TAG": env.get("OLLAMA_TAG") or "unused",
        "LOCAL_LONG_CTX": env["LOCAL_LONG_CTX"],
        "OLLAMA_PORT": env.get("OLLAMA_PORT") or "11434",
        "TURBO_MODEL_LOCAL_DIR": env["TURBO_MODEL_LOCAL_DIR"],
    }
    out = template
    for key, val in values.items():
        out = out.replace(f"@@{key}@@", val)
    return out


def _llamacpp_params(env: Mapping[str, str], *, thinking: bool) -> dict[str, Any]:
    port = env.get("LLAMACPP_PORT") or str(DEFAULT_PORT)
    params: dict[str, Any] = {
        "model": f"openai/{env.get('LOCAL_MODEL_ID') or DEFAULT_MODEL_ID}",
        "api_base": f"http://127.0.0.1:{port}/v1",
        "api_key": "not-needed",
        "input_cost_per_token": 0.0,
        "output_cost_per_token": 0.0,
    }
    if not thinking:
        params["extra_body"] = {"chat_template_kwargs": {"enable_thinking": False}}
    return params


def _is_ollama_only(entry: Mapping[str, Any]) -> bool:
    name = str(entry.get("model_name", ""))
    model = str((entry.get("litellm_params") or {}).get("model", ""))
    return name.startswith(("local-turbo-", "gpt-local-turbo-")) or model.startswith(("ollama/", "ollama_chat/"))


def apply_llamacpp_profile(cfg: dict[str, Any], env: Mapping[str, str]) -> dict[str, Any]:
    cfg = copy.deepcopy(cfg)
    out: list[dict[str, Any]] = []
    for entry in cfg.get("model_list", []):
        name = entry.get("model_name")
        if name in _LLAMACPP_LONG_ALIASES or name in _LLAMACPP_ROUTER_ALIASES:
            entry = {"model_name": name, "litellm_params": _llamacpp_params(env, thinking=True)}
        elif _is_ollama_only(entry):
            continue
        out.append(entry)
        if name in _LLAMACPP_LONG_ALIASES:
            fast = "gpt-local-fast" if name.startswith("gpt-") else "local-fast"
            out.append({"model_name": fast, "litellm_params": _llamacpp_params(env, thinking=False)})
    cfg["model_list"] = out

    names = {e["model_name"] for e in out}
    fallbacks = [
        fb for fb in cfg.get("router_settings", {}).get("fallbacks", [])
        if all(src in names and all(t in names for t in targets) for src, targets in fb.items())
    ]
    fallbacks += [{"local-fast": ["claude-code"]}, {"gpt-local-fast": ["gpt-claude-code"]}]
    cfg.setdefault("router_settings", {})["fallbacks"] = fallbacks
    return cfg


def render(template: str, env: Mapping[str, str]) -> str:
    text = substitute(template, env)
    if env.get("LOCAL_BACKEND", "ollama") != "llamacpp":
        return text
    import yaml

    cfg = apply_llamacpp_profile(yaml.safe_load(text), env)
    header = (
        "# Rendered by scripts/render_litellm_config.py for "
        f"PLATFORM_PROFILE={env.get('PLATFORM_PROFILE', 'unknown')} (LOCAL_BACKEND=llamacpp).\n"
        "# Do not edit; edit config/litellm-config.yaml or the profile and re-render.\n"
    )
    return header + yaml.safe_dump(cfg, sort_keys=False, default_flow_style=False)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--template", type=pathlib.Path, default=TEMPLATE)
    parser.add_argument("--env-file", type=pathlib.Path, default=DETECTED_ENV)
    parser.add_argument("--out", type=pathlib.Path, default=RENDERED)
    args = parser.parse_args(argv)

    if not args.env_file.is_file():
        print(f"error: {args.env_file} not found; run detect first", file=sys.stderr)
        return 2
    env = build_env(read_env_file(args.env_file), os.environ)
    rendered = render(args.template.read_text(encoding="utf-8"), env)
    # The ollama rendering keeps the template's comments, one of which
    # mentions @@LITELLM_MASTER_KEY@@; only the llamacpp YAML has none.
    if env.get("LOCAL_BACKEND") == "llamacpp" and "@@" in rendered:
        print("error: unsubstituted @@PLACEHOLDER@@ left in rendered config", file=sys.stderr)
        return 3
    args.out.write_text(rendered, encoding="utf-8")
    print(f"rendered {args.out} (LOCAL_BACKEND={env.get('LOCAL_BACKEND', 'ollama')})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
