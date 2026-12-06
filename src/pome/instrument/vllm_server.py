"""Launcher: start a PoME-capture-enabled vLLM OpenAI server.

Sets `POME_ENABLE=1` so the `vllm.general_plugins` entry point activates
inside every vLLM process, points `--hf-overrides` at the wrapped architecture,
and execs `vllm serve`.

NOTE: This launcher starts the capture-enabled inference backend. To return
signed PoME envelopes alongside OpenAI responses, run a PoME provider gateway
in front of this server (see `examples/trust_demo/provider.py`).

Run:
    python3 -m pome.instrument.vllm_server --model Qwen/Qwen3-8B \\
        --port 8000 --capture-dir /tmp/pome_capture --max-num-seqs 16
"""

from __future__ import annotations

import argparse
import json
import os
import shlex
from pathlib import Path
from typing import Any


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--served-name", default=None)
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--capture-dir", type=Path, default=Path("/tmp/pome_capture"))
    parser.add_argument("--max-num-seqs", type=int, default=16)
    parser.add_argument("--gpu-mem", type=float, default=0.85)
    parser.add_argument("--dtype", default="bfloat16", choices=["bfloat16", "float16"])
    parser.add_argument("--max-model-len", type=int, default=8192)
    parser.add_argument("--eager", action="store_true", help="fallback: disable CUDA graphs")
    parser.add_argument(
        "--speculative-config",
        default=None,
        help="JSON passed to vLLM V1 --speculative-config",
    )
    parser.add_argument("--enable-prefix-caching", action="store_true")
    parser.add_argument(
        "--extra", default="", help="extra flags appended to vllm serve (shlex-split)"
    )
    parser.add_argument("--hf-extra", default="", help="JSON merged into --hf-overrides")
    args = parser.parse_args()

    args.capture_dir.mkdir(parents=True, exist_ok=True)

    env = os.environ.copy()
    env["POME_ENABLE"] = "1"
    env["POME_CAPTURE_DIR"] = str(args.capture_dir)
    os.environ["POME_ENABLE"] = "1"

    from pome.instrument import vllm_plugin

    extra_tokens = shlex.split(args.extra) if args.extra else []
    arch = _first_architecture(
        args.model,
        trust_remote_code=("--trust-remote-code" in extra_tokens),
    )
    env["POME_TARGET_ARCH"] = arch
    os.environ["POME_TARGET_ARCH"] = arch
    vllm_plugin.register()

    overrides_dict: dict[str, Any] = {"architectures": ["PoME" + arch]}
    if args.hf_extra:
        overrides_dict.update(json.loads(args.hf_extra))
    overrides = json.dumps(overrides_dict)

    cmd = [
        "vllm",
        "serve",
        args.model,
        "--hf-overrides",
        overrides,
        "--served-model-name",
        args.served_name or args.model,
        "--port",
        str(args.port),
        *(["--enforce-eager"] if args.eager else []),
        "--dtype",
        args.dtype,
        "--gpu-memory-utilization",
        str(args.gpu_mem),
        "--max-num-seqs",
        str(args.max_num_seqs),
        "--max-model-len",
        str(args.max_model_len),
    ]
    if args.enable_prefix_caching:
        cmd.append("--enable-prefix-caching")
    if args.speculative_config:
        cmd += ["--speculative-config", args.speculative_config]
    if args.extra:
        cmd += shlex.split(args.extra)
    os.execvpe("vllm", cmd, env)  # noqa: S606


def _first_architecture(model: str, *, trust_remote_code: bool = False) -> str:
    local_cfg = Path(model) / "config.json"
    if local_cfg.is_file():
        data = json.loads(local_cfg.read_text(encoding="utf-8"))
        if data.get("architectures"):
            return str(data["architectures"][0])
    try:
        from huggingface_hub import hf_hub_download  # type: ignore[import-not-found]

        cfg_path = hf_hub_download(model, "config.json")
        data = json.loads(Path(cfg_path).read_text(encoding="utf-8"))
        if data.get("architectures"):
            return str(data["architectures"][0])
    except Exception:  # noqa: BLE001
        pass
    from transformers import AutoConfig

    config = AutoConfig.from_pretrained(model, trust_remote_code=trust_remote_code)
    return str(config.architectures[0])


if __name__ == "__main__":
    main()
