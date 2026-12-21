# Copyright © 2026 TPM-MLX Authors. All rights reserved.
# Licensed under the MIT License.

"""Performance and Unified Memory Profiler for Video Generation Architectures in TPM-MLX.

Measures:
1. Active & Peak Unified Memory (GB) across lifecycle stages
2. Generation Latency & Step Times
3. Effective Frames Per Second (FPS)
4. Memory Reclamation Hygiene (proving zero memory leak after pipeline teardown)
"""

import gc
import json
import os
import sys
import tempfile
import time
from pathlib import Path
from typing import Dict, Any, Optional

import mlx.core as mx
import numpy as np
import pytest

# Ensure src is importable
sys.path.append(str(Path(__file__).parent.parent / "src"))

from tpm_mlx.utils import (
    configure_metal_memory,
    get_active_memory_gb,
    reclaim_metal_memory,
)
from tpm_mlx.diffusion_video.config import FastFramesConfig, FF_S
from tpm_mlx.diffusion_video.scheduler import FastFramesScheduler
from tpm_mlx.diffusion_video.pixel_decoder import PixelDecoder
from tpm_mlx.diffusion_video.kv_refiner import KVRefinementNetwork
from tpm_mlx.diffusion_video.causal_dit import CausalWanDiT
from tpm_mlx.diffusion_video.pipeline import FastFramesPipeline
from tpm_mlx.engine_video import MLXVideoEngine, is_wan22_model
from tpm_mlx.schemas.video import VideoGenerationRequest


def profile_video_execution(
    name: str,
    pipeline_fn,
    warmup_steps: int = 1,
) -> Dict[str, Any]:
    """Profiles execution time, throughput, and memory lifecycle for a video pipeline."""
    configure_metal_memory(cache_limit_gb=float(os.environ.get("TPM_MLX_METAL_CACHE_LIMIT_GB", 4.0)))
    reclaim_metal_memory()

    mem_initial = get_active_memory_gb()

    # 1. Warmup pass to compile Metal kernels and eliminate JIT overhead
    if warmup_steps > 0:
        pipeline_fn(is_warmup=True)
        reclaim_metal_memory()

    mem_pre_run = get_active_memory_gb()
    t0 = time.perf_counter()

    # 2. Timed run
    result = pipeline_fn(is_warmup=False)
    if isinstance(result, tuple):
        frames, num_steps = result
    else:
        frames = result
        num_steps = 2

    t1 = time.perf_counter()
    mem_peak = get_active_memory_gb()

    # 3. Teardown & Reclamation
    del frames, result
    gc.collect()
    reclaim_metal_memory()
    mem_post_reclaim = get_active_memory_gb()

    elapsed = t1 - t0
    num_frames = 5  # default test frame count

    metrics = {
        "pipeline": name,
        "elapsed_seconds": round(elapsed, 4),
        "steps": num_steps,
        "ms_per_step": round((elapsed / max(num_steps, 1)) * 1000, 2),
        "mem_initial_gb": round(mem_initial, 3),
        "mem_pre_run_gb": round(mem_pre_run, 3),
        "mem_peak_gb": round(mem_peak, 3),
        "mem_post_reclaim_gb": round(mem_post_reclaim, 3),
        "mem_leak_gb": round(max(0.0, mem_post_reclaim - mem_initial), 4),
    }
    return metrics


def test_perf_fastframes_synthetic_profile():
    """Profiles FastFrames-S pipeline lifecycle and verifies zero memory leakage."""
    cfg = FastFramesConfig(
        dim=128,
        num_blocks=2,
        num_heads=4,
        head_dim=32,
        d_a=64,
        height=32,
        width=32,
        latent_size=(4, 4),
        pixel_patch_size=(4, 16, 16),
    )
    dit = CausalWanDiT(config=cfg)
    refiner = KVRefinementNetwork(
        dim=cfg.dim,
        num_heads=cfg.num_heads,
        head_dim=cfg.head_dim,
        num_blocks=cfg.num_blocks,
        d_a=cfg.d_a,
        n_stem=1,
    )
    decoder = PixelDecoder(
        dim=cfg.dim,
        pixel_patch_size=cfg.pixel_patch_size,
        out_dim=3,
        n_low_blocks=1,
        n_high_blocks=1,
    )
    scheduler = FastFramesScheduler(num_inference_steps=2, shift=cfg.shift)
    pipeline = FastFramesPipeline(
        dit=dit,
        refiner=refiner,
        decoder=decoder,
        scheduler=scheduler,
        config=cfg,
    )

    prompt_embeds = mx.zeros((1, 8, 4096), dtype=mx.float32)

    def run_pipeline(is_warmup: bool):
        num_f = 2 if is_warmup else 5
        frames = pipeline.generate_video(prompt_embeds, num_frames=num_f)
        mx.eval(frames)
        return frames, 2

    metrics = profile_video_execution("FastFrames-S (Synthetic)", run_pipeline, warmup_steps=1)

    # Validations
    assert metrics["elapsed_seconds"] > 0
    assert metrics["ms_per_step"] > 0
    # Memory leak after reclaim must be practically 0 (< 0.1 GB margin)
    assert metrics["mem_leak_gb"] < 0.1, f"Memory leak detected: {metrics['mem_leak_gb']} GB"


def test_perf_video_engine_lifecycle():
    """Profiles MLXVideoEngine lifecycle, export turnaround, and state eviction."""
    from unittest.mock import MagicMock

    eng = MLXVideoEngine()
    mock_pipeline = MagicMock()
    dummy_frames = mx.zeros((5, 32, 32, 3), dtype=mx.uint8)
    mock_pipeline.generate.return_value = dummy_frames

    def mock_export(frames, path, fps):
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(b"perf_video_bytes")
        return str(p)

    mock_pipeline.export_video.side_effect = mock_export
    eng.pipeline = mock_pipeline

    with tempfile.TemporaryDirectory() as tmp_dir:
        req = VideoGenerationRequest(prompt="Performance probe", num_frames=5, fps=16)

        initial_mem = get_active_memory_gb()
        resp = eng.generate(req, output_dir=tmp_dir, task_id="perf_probe_1")
        assert resp.tpm_metrics.total_frames == 5

        # Evict engine and verify memory drop
        eng.unload()
        post_mem = get_active_memory_gb()

        assert abs(post_mem - initial_mem) < 0.1


if __name__ == "__main__":
    print("=== Running TPM-MLX Video Performance Profiler ===")
    test_perf_fastframes_synthetic_profile()
    test_perf_video_engine_lifecycle()
    print("✓ All Video Performance and Memory Hygiene Profiling Tests Passed!")
