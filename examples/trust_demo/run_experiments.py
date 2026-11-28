"""Demo matrix, provider/verifier topology (2026-11-25).

Topology under test:
  vLLM :8000 (PoME plugin, batching attribution)
    <- provider :8090 (dishonest-capable: none/ghost/posthoc/forged-proofs)
      <- verifier :8080 (owns reference model + canary pool + verdicts)

The key upgrade vs the 2026-11-24 run: proofs must now attribute under
continuous batching, so the load phase expects VERIFIED-SOFT, not DEGRADED.
"""

from __future__ import annotations

import argparse
import concurrent.futures as futures
import json
import subprocess
import time
import urllib.request
from pathlib import Path

RESULTS: dict[str, object] = {}


def _post(url: str, body: dict, timeout: int = 300) -> dict:
    req = urllib.request.Request(
        url, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"}
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read())


def _get(url: str) -> dict:
    with urllib.request.urlopen(url, timeout=30) as resp:
        return json.loads(resp.read())


def _wait_ready(url: str, tries: int = 120) -> None:
    for _ in range(tries):
        try:
            _get(url)
            return
        except Exception:  # noqa: BLE001
            time.sleep(5)
    raise RuntimeError(f"{url} never became ready")


def _kill(pattern: str) -> None:
    subprocess.run(
        [
            "bash",
            "-c",
            f"ps aux | grep -E '{pattern}' | grep -v grep | awk '{{print $2}}' | xargs -r kill -9",
        ],
        check=False,
    )  # noqa: S603, S607
    time.sleep(3)


def _start(cmd: list[str], logfile: str) -> None:
    log = open(logfile, "w")  # noqa: SIM115
    subprocess.Popen(cmd, stdout=log, stderr=log)  # noqa: S603


def start_vllm(
    args: argparse.Namespace, ghost: bool = False, max_seqs: int = 1, prefix_cache: bool = False
) -> None:
    _kill("[v]llm serve")
    cmd = [
        "python3",
        "-m",
        "pome.instrument.vllm_server",
        "--model",
        args.ghost if ghost else args.claimed,
        "--port",
        "8000",
        "--capture-dir",
        "/tmp/pome_capture",
        "--max-num-seqs",
        str(max_seqs),
    ]
    if ghost:
        cmd += ["--served-name", args.claimed]
    if prefix_cache:
        cmd.append("--enable-prefix-caching")
    Path("/tmp/pome_capture").mkdir(exist_ok=True)
    _start(cmd, "vllm_server.log")
    _wait_ready("http://127.0.0.1:8000/v1/models")


def start_provider(args: argparse.Namespace, evil: str = "none") -> None:
    _kill("[p]rovider.py")
    cmd = [
        "python3",
        "examples/trust_demo/provider.py",
        "--model",
        args.claimed,
        "--evil",
        evil,
        "--port",
        "8090",
        "--capture-dir",
        "/tmp/pome_capture",
    ]
    _start(cmd, "provider.log")
    _wait_ready("http://127.0.0.1:8090/openapi.json")


def start_verifier(args: argparse.Namespace, canary: float = 0.0) -> None:
    _kill("[v]erifier_service.py")
    cmd = [
        "python3",
        "examples/trust_demo/verifier_service.py",
        "--model",
        args.claimed,
        "--provider-url",
        "http://127.0.0.1:8090",
        "--port",
        "8080",
        "--canary-probability",
        str(canary),
    ]
    _start(cmd, "verifier.log")
    _wait_ready("http://127.0.0.1:8080/trust/state")


def chat(prompt: str, max_tokens: int = 48) -> dict:
    return _post(
        "http://127.0.0.1:8080/v1/chat/completions",
        {"messages": [{"role": "user", "content": prompt}], "max_tokens": max_tokens},
    )


def phase(
    name: str, args: argparse.Namespace, evil: str, canary: float, ghost: bool = False, n: int = 6
) -> None:
    print(f"=== {name} (evil={evil} canary={canary}) ===", flush=True)
    start_vllm(args, ghost=ghost)
    start_provider(args, evil=evil)
    start_verifier(args, canary=canary)
    tiers = []
    for i in range(n):
        try:
            tiers.append(chat(f"Tell me an interesting fact #{i}.")["pome_verification"]["tier"])
        except Exception as exc:  # noqa: BLE001
            tiers.append(f"ERR:{type(exc).__name__}")
    state = _get("http://127.0.0.1:8080/trust/state")
    RESULTS[name] = {"tiers": tiers, "counters": state["counters"]}
    print(tiers, flush=True)


def load_phase(args: argparse.Namespace) -> None:
    print("=== load: 16 requests, 8 workers, max-num-seqs=8 ===", flush=True)
    start_vllm(args, max_seqs=8)
    start_provider(args, evil="none")
    start_verifier(args, canary=0.0)

    def one(i: int) -> tuple[str, int, float]:
        r = chat(f"Count from {i} to {i + 20}, comma separated.", max_tokens=48)
        v = r["pome_verification"]
        return v["tier"], len(r["choices"][0].get("token_ids") or []), v["latency_ms"]

    t0 = time.perf_counter()
    with futures.ThreadPoolExecutor(max_workers=8) as ex:
        out = list(ex.map(one, range(16)))
    elapsed = time.perf_counter() - t0
    tiers = [t for t, _, _ in out]
    toks = sum(k for _, k, _ in out)
    RESULTS["load"] = {
        "tiers": tiers,
        "elapsed_s": round(elapsed, 2),
        "tok_per_s": round(toks / elapsed, 1),
        "verified_soft": tiers.count("VERIFIED-SOFT"),
        "expectation": "all VERIFIED-SOFT thanks to batching attribution",
    }
    print(tiers, f"{toks / elapsed:.1f} tok/s", flush=True)


def prefix_phase(args: argparse.Namespace) -> None:
    print("=== prefix-cache ===", flush=True)
    start_vllm(args, prefix_cache=True)
    start_provider(args, evil="none")
    start_verifier(args, canary=0.0)
    prefix = "Here is a reference document about hash trees. " * 10
    r1 = chat(prefix + "Q: what structure is described? One word.")
    time.sleep(1)
    r2 = chat(prefix + "Q: are leaves hashed in pairs? Yes or no.")
    RESULTS["prefix_cache"] = {
        "req1": r1["pome_verification"],
        "req2": r2["pome_verification"],
    }
    print(r1["pome_verification"]["tier"], r2["pome_verification"]["tier"], flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--claimed", default="Qwen/Qwen3-1.7B")
    parser.add_argument("--ghost", default="Qwen/Qwen3-0.6B")
    args = parser.parse_args()

    phase("honest", args, evil="none", canary=0.0)
    phase("ghost", args, evil="ghost", canary=0.0, ghost=True)
    phase("posthoc", args, evil="posthoc", canary=0.0)
    phase("forged_no_canary", args, evil="forged-proofs", canary=0.0, ghost=True, n=4)
    phase("forged_with_canary", args, evil="forged-proofs", canary=0.5, ghost=True, n=8)
    load_phase(args)
    prefix_phase(args)
    Path("trust_demo_results.json").write_text(json.dumps(RESULTS, indent=2))
    print(json.dumps(RESULTS, indent=2))


if __name__ == "__main__":
    main()
