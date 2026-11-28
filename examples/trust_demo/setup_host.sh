#!/usr/bin/env bash
# One-shot environment setup for the trust demo (run as root on the GPU host).
set -ex

apt-get update -qq && apt-get install -y -qq git curl >/dev/null 2>&1 || true

pip install -q fastapi uvicorn requests >/dev/null
pip install -q -e /root/pome >/dev/null

# toploc interop: try source build against the image torch (fire-and-forget;
# failure is recorded, the naive engine remains the demo reference).
if python3 -c "import toploc" 2>/dev/null; then
  echo "toploc already importable"
else
  pip uninstall -y -q toploc >/dev/null 2>&1 || true
  pip install -q "git+https://github.com/PrimeIntellect-ai/toploc.git" \
    > /root/toploc_build.log 2>&1 \
    && echo "toploc source build OK" \
    || echo "toploc source build FAILED (see /root/toploc_build.log)"
fi

python3 - <<'PY'
import importlib
for mod in ("vllm", "torch", "transformers", "fastapi", "pome"):
    m = importlib.import_module(mod)
    print(mod, getattr(m, "__version__", "?"))
try:
    import toploc
    print("toploc import OK")
except Exception as e:
    print("toploc import FAILED:", type(e).__name__, str(e)[:120])
PY

# vLLM API surface probe for our launcher
python3 - <<'PY'
checks = []
try:
    from vllm.model_executor.models.registry import ModelRegistry
    from vllm.model_executor.models.registry import _VLLM_MODELS  # noqa: F401
    checks.append(("ModelRegistry", hasattr(ModelRegistry, "register_model") and hasattr(ModelRegistry, "get_model_cls")))
except Exception as e:
    checks.append(("ModelRegistry", f"ERR {e}"))
try:
    from vllm.entrypoints.openai.cli_args import make_arg_parser
    checks.append(("make_arg_parser", True))
except Exception as e:
    checks.append(("make_arg_parser", f"ERR {e}"))
try:
    from vllm.utils import FlexibleArgumentParser
    checks.append(("FlexibleArgumentParser", True))
except Exception as e:
    checks.append(("FlexibleArgumentParser", f"ERR {e}"))
try:
    from vllm.entrypoints.openai.api_server import run_server
    checks.append(("run_server", True))
except Exception as e:
    checks.append(("run_server", f"ERR {e}"))
for name, ok in checks:
    print(name, "=", ok)
PY
echo SETUP_DONE
