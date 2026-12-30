"""llama.cpp (`llama-server`) backend for non-Apple platform profiles.

The Mac profile serves the local tiers from Ollama. Platform profiles that
set ``LOCAL_BACKEND=llamacpp`` in config/detected.env (e.g. the Surface
Book 3 profile in config/profiles/surface-book-3.env) serve them from a
single ``llama-server`` process instead, because Qwen4-35B-A3B on a
4-6 GB NVIDIA GPU needs llama.cpp-only placement controls: MoE experts in
system RAM, the 20B n-gram "engram" table read lazily from SSD, and the
dense layers in VRAM (auto-fit on 6 GB and up, explicit on 4 GB).

``build_llama_server_argv`` is the single source of truth for the server
command line. scripts/windows/start.ps1, router.backend_lifecycle and the
tests all call it, so the flags cannot drift between platforms.

CLI (used by the PowerShell launcher)::

    python -m router.llamacpp_backend --print-json
"""
from __future__ import annotations

import argparse
import json
import os
import pathlib
import shlex
import sys
from collections.abc import Mapping

REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
DETECTED_ENV = REPO_ROOT / "config" / "detected.env"

DEFAULT_PORT = 8080
DEFAULT_CTX = 32768
DEFAULT_KV_CACHE_TYPE = "q8_0"
DEFAULT_MODEL_ID = "qwen4-35b-a3b"

# Qwen4 model-card sampling for thinking mode (the local-long default).
# local-fast overrides these per request with the non-thinking values.
_THINKING_SAMPLING = ("--temp", "1.0", "--top-p", "0.95", "--top-k", "20", "--min-p", "0.0")

# Below this much VRAM, place layers explicitly instead of using --fit.
# --fit keeps 1 GiB free, which on a 4 GB card (~3.3 GiB free on Windows)
# leaves about half the layers on the CPU. Same threshold as the quant
# choice in scripts/windows/install.ps1.
SMALL_GPU_BELOW_MB = 5800
# Every layer on the GPU, all 40 layers of experts in RAM. With UD-Q3_K_XL at
# 32K context this needs ~3.1 GiB; the default micro-batch of 512 needs
# ~3.4 GiB and does not fit.
_SMALL_GPU_PLACEMENT = (
    "--fit", "off", "--n-gpu-layers", "99", "--n-cpu-moe", "40", "--ubatch-size", "256",
)
_PLACEMENT_FLAGS = frozenset({
    "-fit", "--fit", "-ngl", "--gpu-layers", "--n-gpu-layers",
    "-cmoe", "--cpu-moe", "-ncmoe", "--n-cpu-moe", "-ot", "--override-tensor",
})


def read_env_file(path: pathlib.Path = DETECTED_ENV) -> dict[str, str]:
    out: dict[str, str] = {}
    if not path.is_file():
        return out
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, val = line.partition("=")
        val = val.split(" #", 1)[0].strip().strip('"').strip("'")
        out[key.strip()] = val
    return out


def merged_env(file_env: Mapping[str, str] | None = None) -> dict[str, str]:
    """detected.env values overlaid by real environment variables."""
    env = dict(read_env_file() if file_env is None else file_env)
    for key, val in os.environ.items():
        if key.startswith(("LLAMACPP_", "LOCAL_")):
            env[key] = val
    return env


def _int(env: Mapping[str, str], key: str, default: int) -> int:
    try:
        return int(str(env.get(key, "")).strip() or default)
    except ValueError:
        return default


def _flag(env: Mapping[str, str], key: str, default: str) -> bool:
    return str(env.get(key, default)).strip().lower() in {"1", "true", "yes", "on"}


def build_llama_server_argv(env: Mapping[str, str]) -> list[str]:
    """Return the llama-server argv for the given profile env.

    Raises ValueError when LOCAL_MODEL_FILE is unset, since llama-server
    would otherwise start and exit immediately with a less obvious error.
    """
    model_file = str(env.get("LOCAL_MODEL_FILE", "")).strip()
    if not model_file:
        raise ValueError(
            "LOCAL_MODEL_FILE is not set in config/detected.env; "
            "run scripts/windows/install.ps1 (or set it to the first GGUF shard)"
        )

    kv = str(env.get("LLAMACPP_KV_CACHE_TYPE", DEFAULT_KV_CACHE_TYPE)).strip() or DEFAULT_KV_CACHE_TYPE
    argv = [
        str(env.get("LLAMACPP_BIN", "")).strip() or "llama-server",
        "--model", model_file,
        "--alias", str(env.get("LOCAL_MODEL_ID", DEFAULT_MODEL_ID)).strip() or DEFAULT_MODEL_ID,
        "--host", "127.0.0.1",
        "--port", str(_int(env, "LLAMACPP_PORT", DEFAULT_PORT)),
        "--ctx-size", str(_int(env, "LOCAL_LONG_CTX", DEFAULT_CTX)),
        # One slot: local-fast and local-long share this process, and a
        # second slot would halve the context and double the recurrent state.
        "--parallel", "1",
        "--jinja",
        "--flash-attn", "on",
        "--cache-type-k", kv,
        "--cache-type-v", kv,
        *_THINKING_SAMPLING,
    ]

    threads = _int(env, "LLAMACPP_THREADS", 0)
    if threads > 0:
        argv += ["--threads", str(threads)]

    # Keep the n-gram embedding table on SSD (read per token via mmap)
    # instead of resident in RAM: ~11.5 GB saved for the IQ4_NL table.
    # Do not add `--override-tensor per_layer_token_embd=CPU`, as many guides
    # do: lazy mode already keeps the table off the GPU, and any tensor
    # override makes --fit abort and load every layer onto the GPU.
    if _flag(env, "LLAMACPP_ENGRAM_ON_DISK", "1"):
        argv += ["--load-mode", "mmap", "--lazy-mode", "on"]

    mtp = _int(env, "LLAMACPP_MTP_DRAFT", 0)
    if mtp > 0:
        argv += ["--spec-type", "draft-mtp", "--spec-draft-n-max", str(mtp)]

    extra = shlex.split(str(env.get("LLAMACPP_EXTRA_ARGS", "")).strip(), posix=os.name != "nt")
    if 0 < _int(env, "GPU_VRAM_MB", 0) < SMALL_GPU_BELOW_MB and _PLACEMENT_FLAGS.isdisjoint(extra):
        argv += _SMALL_GPU_PLACEMENT
    # Last, so a repeated flag such as --ubatch-size overrides ours.
    return argv + extra


def health_url(env: Mapping[str, str]) -> str:
    return f"http://127.0.0.1:{_int(env, 'LLAMACPP_PORT', DEFAULT_PORT)}/health"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--print-json", action="store_true", help="print argv as a JSON array")
    args = parser.parse_args(argv)
    try:
        cmd = build_llama_server_argv(merged_env())
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    print(json.dumps(cmd) if args.print_json else shlex.join(cmd))
    return 0


if __name__ == "__main__":
    sys.exit(main())
