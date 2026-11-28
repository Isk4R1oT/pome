"""Launcher: start a capture-enabled vLLM OpenAI server.

The PoME capture wrapper is registered through the `vllm.general_plugins`
entry point (see vllm_plugin.py), so `vllm serve` loads it in every vLLM
process automatically. This launcher only (1) points the model config at the
wrapped architecture and (2) execs `vllm serve` with capture-safe flags.

Run:
    python3 -m pome.instrument.vllm_server --model Qwen/Qwen3-1.7B \
        --port 8000 --capture-dir /tmp/pome_capture --max-num-seqs 1
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--served-name", default=None)
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--capture-dir", type=Path, default=Path("/tmp/pome_capture"))
    parser.add_argument("--max-num-seqs", type=int, default=1)
    parser.add_argument("--gpu-mem", type=float, default=0.45)
    parser.add_argument("--dtype", default="bfloat16", choices=["bfloat16", "float16"])
    parser.add_argument("--max-model-len", type=int, default=8192)
    parser.add_argument("--eager", action="store_true", help="fallback: disable CUDA graphs")
    parser.add_argument("--spec-method", default=None)
    parser.add_argument("--spec-tokens", type=int, default=None)
    parser.add_argument("--enable-prefix-caching", action="store_true")
    parser.add_argument(
        "--extra", default="", help="extra flags appended to vllm serve (shlex-split)"
    )
    parser.add_argument("--hf-extra", default="", help="JSON merged into --hf-overrides")
    args = parser.parse_args()

    args.capture_dir.mkdir(parents=True, exist_ok=True)

    # In-process registration makes failures loud before spawn; the entry
    # point repeats it inside every vLLM process.
    from pome.instrument import vllm_plugin

    vllm_plugin.register()
    arch = _first_architecture(args.model)
    import json

    overrides_dict: dict = {"architectures": ["PoME" + arch]}
    if args.hf_extra:
        overrides_dict.update(json.loads(args.hf_extra))
    overrides = json.dumps(overrides_dict)

    env = os.environ.copy()
    env["POME_CAPTURE_DIR"] = str(args.capture_dir)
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
        *( ["--enforce-eager"] if args.eager else [] ),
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
    if args.spec_method:
        cmd += ["--spec-method", args.spec_method]
    if args.spec_tokens:
        cmd += ["--spec-tokens", str(args.spec_tokens)]
    if args.extra:
        import shlex

        cmd += shlex.split(args.extra)
    sys.exit(subprocess.call(cmd, env=env))  # noqa: S603


def _first_architecture(model: str) -> str:
    from transformers import AutoConfig

    config = AutoConfig.from_pretrained(model)
    return config.architectures[0]


if __name__ == "__main__":
    main()
