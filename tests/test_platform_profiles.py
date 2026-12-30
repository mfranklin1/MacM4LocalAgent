"""Platform profiles: config rendering, llama-server argv, local-fast routing.

The Mac profile (LOCAL_BACKEND=ollama) must render exactly as the old sed
call did. The Surface Book 3 profile (LOCAL_BACKEND=llamacpp) must point
every local tier at one llama-server process without breaking the
fallback invariants guarded by tests/test_config_fallbacks.py.
"""
from __future__ import annotations

import importlib.util
import pathlib

import pytest
import yaml

from router import llamacpp_backend as lb

REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
TEMPLATE = (REPO_ROOT / "config" / "litellm-config.yaml").read_text(encoding="utf-8")
SURFACE_PROFILE = REPO_ROOT / "config" / "profiles" / "surface-book-3.env"

_spec = importlib.util.spec_from_file_location(
    "render_litellm_config", REPO_ROOT / "scripts" / "render_litellm_config.py"
)
render_mod = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(render_mod)  # type: ignore[union-attr]

MAC_ENV = {
    "OLLAMA_TAG": "qwen3-coder-next:q8_0",
    "LOCAL_LONG_CTX": "131072",
    "OLLAMA_PORT": "11434",
    "TURBO_MODEL_LOCAL_DIR": "/models/turbo",
}


@pytest.fixture(autouse=True)
def _no_profile_env_vars(monkeypatch: pytest.MonkeyPatch) -> None:
    # Real env vars win over detected.env in merged_env(), and other tests
    # (via scripts/run_litellm.py) copy the host's detected.env into
    # os.environ -- so clear them to test the profile files in isolation.
    import os

    for key in list(os.environ):
        if key.startswith(("LOCAL_", "LLAMACPP_")):
            monkeypatch.delenv(key)


def _surface_env(**overrides: str) -> dict[str, str]:
    env = render_mod.build_env(lb.read_env_file(SURFACE_PROFILE), {"HOME": "/home/test"})
    env["LOCAL_MODEL_FILE"] = r"C:\models\Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf"
    env.update(overrides)
    return env


def _models(cfg: dict) -> dict[str, dict]:
    return {m["model_name"]: m["litellm_params"] for m in cfg["model_list"]}


def _fallbacks(cfg: dict) -> dict[str, list[str]]:
    out: dict[str, list[str]] = {}
    for entry in cfg["router_settings"]["fallbacks"]:
        out.update(entry)
    return out


# ---- Mac / Ollama rendering ---------------------------------------------------

def test_ollama_render_is_plain_placeholder_substitution() -> None:
    expected = TEMPLATE
    for key, val in MAC_ENV.items():
        expected = expected.replace(f"@@{key}@@", val)
    assert render_mod.render(TEMPLATE, MAC_ENV) == expected


def test_ollama_render_keeps_mac_tiers() -> None:
    cfg = yaml.safe_load(render_mod.render(TEMPLATE, MAC_ENV))
    models = _models(cfg)
    assert models["local-long"]["model"] == "ollama_chat/qwen3-coder-next:q8_0"
    assert "local-fast" not in models
    assert "local-agent" in models


def test_ollama_render_requires_ollama_keys() -> None:
    with pytest.raises(SystemExit):
        render_mod.render(TEMPLATE, {"LOCAL_LONG_CTX": "1", "TURBO_MODEL_LOCAL_DIR": "x"})


# ---- Surface Book / llama.cpp rendering ----------------------------------------

@pytest.fixture
def surface_cfg() -> dict:
    text = render_mod.render(TEMPLATE, _surface_env())
    assert "@@" not in text
    return yaml.safe_load(text)


def test_llamacpp_local_tiers_point_at_llama_server(surface_cfg: dict) -> None:
    models = _models(surface_cfg)
    for name in ("local-long", "gpt-local-long", "local-fast", "gpt-local-fast", "hybrid-auto"):
        assert models[name]["model"] == "openai/qwen4-35b-a3b", name
        assert models[name]["api_base"] == "http://127.0.0.1:8080/v1", name


def test_llamacpp_fast_tier_disables_thinking(surface_cfg: dict) -> None:
    models = _models(surface_cfg)
    assert models["local-fast"]["extra_body"] == {"chat_template_kwargs": {"enable_thinking": False}}
    assert "extra_body" not in models["local-long"]


def test_llamacpp_drops_ollama_only_tiers(surface_cfg: dict) -> None:
    models = _models(surface_cfg)
    for gone in ("local-agent", "gpt-local-agent", "local-coder-14b", "local-coder-32b", "local-turbo-256k"):
        assert gone not in models
    assert not any(str(p.get("model", "")).startswith("ollama") for p in models.values())


def test_llamacpp_keeps_claude_tiers_and_router_callback(surface_cfg: dict) -> None:
    models = _models(surface_cfg)
    for name in ("claude-code", "claude-haiku-4-5", "claude-sonnet-5", "claude-opus-4-8", "gpt-claude-code"):
        assert name in models
    assert surface_cfg["litellm_settings"]["callbacks"] == ["router.route_by_size.proxy_handler_instance"]


def test_llamacpp_fallback_invariants(surface_cfg: dict) -> None:
    fb = _fallbacks(surface_cfg)
    assert fb["claude-code"] == ["local-long"]
    assert fb["local-long"] == ["claude-code"]
    assert fb["local-fast"] == ["claude-code"]
    for big in ("claude-sonnet-5", "claude-opus-4-8", "gpt-claude-sonnet-5", "gpt-claude-opus-4-8"):
        assert not any(t.startswith(("local-", "gpt-local-")) for t in fb.get(big, []))
    names = set(_models(surface_cfg))
    for src, targets in fb.items():
        assert src in names and set(targets) <= names, (src, targets)


def test_llamacpp_render_honours_port_and_model_id() -> None:
    cfg = yaml.safe_load(render_mod.render(TEMPLATE, _surface_env(LLAMACPP_PORT="9090", LOCAL_MODEL_ID="q4")))
    assert _models(cfg)["local-long"]["api_base"] == "http://127.0.0.1:9090/v1"
    assert _models(cfg)["local-long"]["model"] == "openai/q4"


# ---- profile file invariants -------------------------------------------------

def test_surface_profile_routing_matches_context() -> None:
    env = lb.read_env_file(SURFACE_PROFILE)
    assert env["LOCAL_BACKEND"] == "llamacpp"
    assert env["ROUTE_LONG_MAX"] == env["LOCAL_LONG_CTX"]
    assert 0 < int(env["LOCAL_FAST_MAX"]) < int(env["ROUTE_LONG_MAX"])


def test_surface_profile_has_no_inline_comments() -> None:
    # router/route_by_size.py's detected.env reader does not strip
    # trailing comments, so a value like `8192  # note` would crash int().
    for line in SURFACE_PROFILE.read_text(encoding="utf-8").splitlines():
        if "=" in line and not line.lstrip().startswith("#"):
            assert "#" not in line.split("=", 1)[1], line


# ---- llama-server argv -------------------------------------------------------

def test_llama_server_argv_for_surface_profile() -> None:
    argv = lb.build_llama_server_argv(_surface_env(LLAMACPP_BIN=r"C:\llama\llama-server.exe"))
    joined = " ".join(argv)
    assert argv[0] == r"C:\llama\llama-server.exe"
    assert argv[argv.index("--ctx-size") + 1] == "32768"
    assert argv[argv.index("--port") + 1] == "8080"
    assert argv[argv.index("--alias") + 1] == "qwen4-35b-a3b"
    assert argv[argv.index("--host") + 1] == "127.0.0.1"
    assert "--cache-type-k q8_0" in joined and "--cache-type-v q8_0" in joined
    assert "--lazy-mode on" in joined
    assert "--jinja" in argv
    assert argv[argv.index("--threads") + 1] == "4"
    assert "--spec-type" not in argv


def test_llama_server_argv_optional_flags() -> None:
    argv = lb.build_llama_server_argv(
        _surface_env(LLAMACPP_MTP_DRAFT="1", LLAMACPP_ENGRAM_ON_DISK="0",
                     LLAMACPP_EXTRA_ARGS="--n-cpu-moe 40 --moe-cache-mib 1024")
    )
    assert argv[argv.index("--spec-draft-n-max") + 1] == "1"
    assert "--lazy-mode" not in argv
    assert argv[-4:] == ["--n-cpu-moe", "40", "--moe-cache-mib", "1024"]


@pytest.mark.parametrize("vram_mb", ["", "0", "4096", "6144"])
def test_llama_server_argv_never_sets_tensor_override(vram_mb: str) -> None:
    # llama.cpp's --fit aborts when any tensor override is set and then
    # loads every layer onto the GPU (~18.7 GB for UD-Q3_K_XL).
    argv = lb.build_llama_server_argv(_surface_env(GPU_VRAM_MB=vram_mb))
    assert "--override-tensor" not in argv and "-ot" not in argv


def test_small_gpu_gets_explicit_placement() -> None:
    argv = lb.build_llama_server_argv(_surface_env(GPU_VRAM_MB="4096"))
    assert argv[-8:] == ["--fit", "off", "--n-gpu-layers", "99", "--n-cpu-moe", "40", "--ubatch-size", "256"]


@pytest.mark.parametrize("vram_mb", ["", "0", "6144", "8192"])
def test_other_gpus_keep_auto_fit(vram_mb: str) -> None:
    argv = lb.build_llama_server_argv(_surface_env(GPU_VRAM_MB=vram_mb))
    assert "--fit" not in argv and "--n-gpu-layers" not in argv


def test_small_gpu_placement_yields_to_extra_args() -> None:
    own = lb.build_llama_server_argv(
        _surface_env(GPU_VRAM_MB="4096", LLAMACPP_EXTRA_ARGS="--fit off -ngl 30 --n-cpu-moe 40"))
    assert own.count("--fit") == 1 and "--n-gpu-layers" not in own
    # A non-placement flag keeps the placement and comes last, so it wins.
    ub = lb.build_llama_server_argv(_surface_env(GPU_VRAM_MB="4096", LLAMACPP_EXTRA_ARGS="--ubatch-size 128"))
    assert "--n-cpu-moe" in ub and ub[-2:] == ["--ubatch-size", "128"]


def test_llama_server_argv_requires_model_file() -> None:
    with pytest.raises(ValueError, match="LOCAL_MODEL_FILE"):
        lb.build_llama_server_argv(_surface_env(LOCAL_MODEL_FILE=""))


def test_backend_lifecycle_llamacpp_kind(monkeypatch: pytest.MonkeyPatch) -> None:
    from router.backend_lifecycle import _backend_start_command

    surface = _surface_env()
    monkeypatch.setattr(lb, "read_env_file", lambda *a, **k: surface)
    argv = _backend_start_command("llamacpp", port=8099, max_context=16384, model_path="/m/x.gguf")
    assert argv[argv.index("--port") + 1] == "8099"
    assert argv[argv.index("--ctx-size") + 1] == "16384"
    assert argv[argv.index("--model") + 1] == "/m/x.gguf"


def test_llamacpp_cli_prints_json(monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    import json

    surface = _surface_env()
    monkeypatch.setattr(lb, "read_env_file", lambda *a, **k: surface)
    assert lb.main(["--print-json"]) == 0
    assert json.loads(capsys.readouterr().out)[0] == "llama-server"


# ---- router: local-fast + native thinking --------------------------------------

def test_decide_tier_local_fast_when_enabled(monkeypatch: pytest.MonkeyPatch) -> None:
    import router.route_by_size as rrs

    monkeypatch.setattr(rrs, "LOCAL_FAST_MAX", 8192)
    model, reason, _ = rrs.decide_tier([{"role": "user", "content": "what does this regex do?"}])
    assert model == "local-fast"
    assert "8192" in reason


def test_decide_tier_above_fast_max_goes_long(monkeypatch: pytest.MonkeyPatch) -> None:
    import router.route_by_size as rrs

    monkeypatch.setattr(rrs, "LOCAL_FAST_MAX", 100)
    monkeypatch.setattr(rrs, "ROUTE_LONG_MAX", 32768)
    model, _, _ = rrs.decide_tier([{"role": "user", "content": "x" * 4000}])
    assert model == "local-long"


def test_local_fast_counts_as_local() -> None:
    import router.route_by_size as rrs
    from router.overgeneration_control import _is_local

    assert rrs._is_local_model_name("local-fast")
    assert rrs._is_local_model_name("gpt-local-fast")
    assert _is_local("openai/qwen4-35b-a3b")
    assert rrs._is_tool_native_model("local-fast")


def test_native_thinking_floor_only_for_local_long(monkeypatch: pytest.MonkeyPatch) -> None:
    import router.route_by_size as rrs

    monkeypatch.setenv("LOCAL_NATIVE_THINKING", "1")
    assert rrs._thinks_natively("local-long")
    assert rrs._thinks_natively("gpt-local-long")
    assert not rrs._thinks_natively("local-fast")
    monkeypatch.setenv("LOCAL_NATIVE_THINKING", "0")
    assert not rrs._thinks_natively("local-long")


def test_qwen4_never_gets_qwen3_think_directive(monkeypatch: pytest.MonkeyPatch) -> None:
    from router.overgeneration_control import _model_supports_think

    monkeypatch.delenv("OLLAMA_TAG", raising=False)
    assert not _model_supports_think("local-long")
    assert not _model_supports_think("openai/qwen4-35b-a3b")


# ---- dashboard monitor -------------------------------------------------------

def test_monitor_probes_llama_server_on_llamacpp_profile(monkeypatch: pytest.MonkeyPatch) -> None:
    from dashboard import monitor

    surface = _surface_env()
    monkeypatch.setattr(lb, "read_env_file", lambda *a, **k: surface)
    ep = monitor._local_backend_endpoint()
    assert (ep["key"], ep["port"], ep["path"]) == ("llamacpp", 8080, "/health")

    monkeypatch.setattr(lb, "read_env_file", lambda *a, **k: dict(MAC_ENV))
    assert monitor._local_backend_endpoint()["key"] == "ollama"
