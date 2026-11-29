"""`mlcore.core` must stay framework-free: importing it may not pull in any ML library."""

import subprocess
import sys

FORBIDDEN = ["torch", "sklearn", "xgboost", "wandb", "numpy", "jax", "tensorflow"]


def test_core_import_pulls_in_no_framework() -> None:
    code = (
        "import sys, mlcore.core\n"
        f"bad = [m for m in {FORBIDDEN!r} if m in sys.modules]\n"
        "assert not bad, f'core imported frameworks: {bad}'\n"
    )
    result = subprocess.run([sys.executable, "-I", "-c", code], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
