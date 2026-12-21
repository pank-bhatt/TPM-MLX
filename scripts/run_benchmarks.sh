#!/usr/bin/env bash
# Copyright © 2026 TPM-MLX Authors. All rights reserved.
# Licensed under the MIT License.
#
# Process-Isolated Benchmark and Test Runner for TPM-MLX.
# Runs test suites in independent subprocesses to ensure clean C++ Nanobind
# type registries and 100% Unified Memory reclamation between engine suites.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${PROJECT_ROOT}"

# Resolve Python environment
if [[ -x "${PROJECT_ROOT}/.venv/bin/python" ]]; then
    PYTHON="${PROJECT_ROOT}/.venv/bin/python"
elif command -v python3 >/dev/null 2>&1; then
    PYTHON="$(command -v python3)"
else
    echo "Error: Python executable not found." >&2
    exit 1
fi

export TPM_MLX_METAL_CACHE_LIMIT_GB="${TPM_MLX_METAL_CACHE_LIMIT_GB:-2.0}"

echo "=========================================================="
echo "  TPM-MLX Process-Isolated Benchmark Suite Runner"
echo "  Python: $(${PYTHON} --version)"
echo "  Metal Cache Limit: ${TPM_MLX_METAL_CACHE_LIMIT_GB} GB"
echo "=========================================================="

FAILED_SUITES=()

run_suite() {
    local suite_name="$1"
    shift
    local test_files=("$@")

    echo ""
    echo "----------------------------------------------------------"
    echo "▶ Running Suite: ${suite_name}"
    echo "  Files: ${test_files[*]}"
    echo "----------------------------------------------------------"

    local start_time
    start_time=$(python3 -c 'import time; print(time.time())')

    if "${PYTHON}" -m pytest "${test_files[@]}"; then
        local end_time
        end_time=$(python3 -c 'import time; print(time.time())')
        local elapsed
        elapsed=$(python3 -c "print(round(${end_time} - ${start_time}, 2))")
        echo "✓ ${suite_name} passed in ${elapsed}s (Subprocess memory fully returned to macOS)."
    else
        echo "✗ ${suite_name} FAILED."
        FAILED_SUITES+=("${suite_name}")
    fi
}

# 1. Architecture & Core Validation Suite
run_suite "Architecture & Core" \
    benchmarks/test_architecture.py

# 2. Text LLM & MTP Speculative Engine Suite
run_suite "Text & MTP Speculation" \
    benchmarks/test_mtp.py \
    benchmarks/test_engine.py

# 3. 2D Diffusion Suite
run_suite "2D Image Diffusion" \
    benchmarks/test_image_engine.py

# 4. 3D Mesh & Texture Synthesis Suite
run_suite "3D Mesh Synthesis" \
    benchmarks/test_3d_engine.py

# 5. Video Generation & FastFrames-S / Wan2.2 Suite
run_suite "Video Diffusion & FastFrames" \
    benchmarks/test_wan22_pipeline.py \
    benchmarks/test_video_engine.py \
    benchmarks/test_video_director.py \
    benchmarks/test_perf_video.py

echo ""
echo "=========================================================="
if [[ ${#FAILED_SUITES[@]} -eq 0 ]]; then
    echo "🎉 ALL BENCHMARK SUITES PASSED CLEANLY!"
    echo "=========================================================="
    exit 0
else
    echo "❌ THE FOLLOWING SUITES HAD FAILURES:"
    for suite in "${FAILED_SUITES[@]}"; do
        echo "   - ${suite}"
    done
    echo "=========================================================="
    exit 1
fi
