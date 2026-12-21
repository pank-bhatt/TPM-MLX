# Copyright © 2026 TPM-MLX Authors. All rights reserved.
# Licensed under the MIT License.

import os
import sys

# Ensure ONNX Runtime and Azure telemetry background workers do not race during process exit
os.environ.setdefault("ORT_DISABLE_TELEMETRY", "1")
os.environ.setdefault("AZURE_CORE_COLLECT_TELEMETRY", "0")

# Guard against execution under obsolete system Python versions (e.g. system Python 3.9)
if sys.version_info < (3, 10):
    raise RuntimeError(
        f"TPM-MLX requires Python >= 3.10 on Apple Silicon, but was invoked with "
        f"Python {sys.version_info.major}.{sys.version_info.minor} ({sys.executable}). "
        f"Please run within your virtual environment (.venv)."
    )


def hello() -> str:
    return "Hello from tpm-mlx!"
