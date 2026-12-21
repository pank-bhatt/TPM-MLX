# Copyright © 2026 TPM-MLX Authors. All rights reserved.
# Licensed under the MIT License.

"""Pytest configuration and Metal memory lifecycle management for TPM-MLX benchmarks."""

import gc
import os
import pytest
import mlx.core as mx

from tpm_mlx.utils import configure_metal_memory, reclaim_metal_memory


def pytest_configure(config):
    """Sets a deterministic Metal allocator cache ceiling and disables telemetry for the test session."""
    os.environ["ORT_DISABLE_TELEMETRY"] = "1"
    os.environ["AZURE_CORE_COLLECT_TELEMETRY"] = "0"
    # Ensure Metal cache does not grow unboundedly during synthetic passes
    configure_metal_memory(cache_limit_gb=float(os.environ.get("TPM_MLX_METAL_CACHE_LIMIT_GB", 2.0)))



@pytest.fixture(autouse=True)
def per_test_metal_cleanup():
    """Teardown fixture that clears Metal cache and resets peak memory after every test."""
    yield
    gc.collect()
    reclaim_metal_memory()
