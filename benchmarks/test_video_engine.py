# Copyright © 2026 TPM-MLX Authors. All rights reserved.
# Licensed under the MIT License.

"""Unit tests for Phase 1 FastFrames-S video generation architecture in native MLX."""

import os
from pathlib import Path
import pytest
import mlx.core as mx

from tpm_mlx.diffusion_video.config import FastFramesConfig, FF_S
from tpm_mlx.diffusion_video.scheduler import FastFramesScheduler
from tpm_mlx.diffusion_video.pixel_decoder import PixelDecoder, align_frames, unpatchify_tokens
from tpm_mlx.diffusion_video.kv_refiner import KVRefinementNetwork
from tpm_mlx.diffusion_video.causal_dit import CausalWanDiT
from tpm_mlx.diffusion_video.pipeline import FastFramesPipeline


def test_fastframes_config():
    """Validates FastFrames-S numerical recipe and geometry parameters."""
    cfg = FF_S
    assert cfg.name == "FF-S"
    assert cfg.dim == 1536
    assert cfg.num_blocks == 30
    assert cfg.num_heads == 12
    assert cfg.head_dim == 128
    assert cfg.d_a == 768
    assert cfg.fps == 16
    assert cfg.height == 480
    assert cfg.width == 832
    assert cfg.num_latent_frames == 21
    assert cfg.num_pixel_frames == 81
    assert len(cfg.timesteps) == 2


def test_fastframes_scheduler_2step():
    """Validates the 2-step flow matching scheduler sigmas and Euler update."""
    scheduler = FastFramesScheduler(num_inference_steps=2, shift=5.0)
    assert len(scheduler.sigmas) == 2
    assert abs(scheduler.sigmas[0].item() - 1.0) < 1e-4
    assert abs(scheduler.sigmas[1].item() - 0.8333333) < 1e-4
    
    # Test step from t=1000 to t=833.33
    sample = mx.ones((1, 10, 1536), dtype=mx.float32)
    flow = mx.ones((1, 10, 1536), dtype=mx.float32) * 2.0
    
    # Step 1: t=1000 (sigma=1.0) -> t=833.33 (sigma=0.8333)
    # dt = 0.8333333 - 1.0 = -0.1666667
    sample_next = scheduler.step(flow, timestep=1000.0, sample=sample)
    expected = 1.0 + 2.0 * (-0.16666667)
    assert abs(sample_next[0, 0, 0].item() - expected) < 1e-4
    
    # Step 2: t=833.33 -> t=0 (final step)
    # dt = 0.0 - 0.8333333 = -0.8333333
    clean_sample = scheduler.step(flow, timestep=833.3333, sample=sample_next, to_final=True)
    expected_clean = expected + 2.0 * (-0.8333333)
    assert abs(clean_sample[0, 0, 0].item() - expected_clean) < 1e-4


def test_unpatchify_and_align_frames():
    """Validates unpatchify tensor permutations and frame alignment."""
    B, F, H, W = 1, 2, 4, 4
    p_t, p_h, p_w = 4, 16, 16
    C = 3
    L = H * W
    tokens = mx.zeros((B, F, L, p_t * p_h * p_w * C), dtype=mx.float32)
    
    pixels = unpatchify_tokens(tokens, (F, H, W), patch_size=(p_t, p_h, p_w), out_dim=C)
    assert pixels.shape == (B, F * p_t, H * p_h, W * p_w, C)
    assert pixels.shape == (1, 8, 64, 64, 3)
    
    # Test align_frames drops 3 leading frames (84 -> 81)
    dummy_84 = mx.zeros((1, 84, 480, 832, 3), dtype=mx.float32)
    aligned_81 = align_frames(dummy_84, num_frames=81)
    assert aligned_81.shape == (1, 81, 480, 832, 3)


def test_pixel_decoder_mlx_architecture():
    """Validates PixelDecoder forward pass with synthetic activations."""
    dim = 256  # Small test dimension for quick evaluation
    decoder = PixelDecoder(dim=dim, pixel_patch_size=(2, 4, 4), out_dim=3, n_low_blocks=1, n_high_blocks=1)
    
    F, H, W = 2, 4, 4
    L = H * W
    x = mx.zeros((1, F * L, dim), dtype=mx.float32)
    e_mod = mx.zeros((1, 2, F, dim), dtype=mx.float32)
    
    pixels = decoder(x, e_mod, (F, H, W))
    mx.eval(pixels)
    assert pixels.shape == (1, F * 2, H * 4, W * 4, 3)
    assert pixels.shape == (1, 4, 16, 16, 3)


def test_kv_refiner_mlx_architecture():
    """Validates KVRefinementNetwork forward pass with synthetic activations."""
    dim = 128
    num_blocks = 2
    d_a = 64
    refiner = KVRefinementNetwork(dim=dim, num_heads=4, head_dim=32, num_blocks=num_blocks, d_a=d_a, n_stem=1)
    
    S = 16
    nK = mx.zeros((num_blocks, S, dim), dtype=mx.float32)
    nV = mx.zeros((num_blocks, S, dim), dtype=mx.float32)
    x0_latent = mx.zeros((1, S, dim), dtype=mx.float32)
    
    k_ref, v_ref = refiner(nK, nV, x0_latent, t_refine=833.3333)
    mx.eval(k_ref, v_ref)
    assert k_ref.shape == (num_blocks, S, dim)
    assert v_ref.shape == (num_blocks, S, dim)


def test_official_weights_forward_pass_if_cached():
    """Validates forward passes with real Hugging Face FastFrames-S weights if present."""
    cache_dir = Path.home() / ".cache/huggingface/hub/models--apple--FastFrames-S/snapshots"
    if not cache_dir.exists():
        pytest.skip("FastFrames-S weights not downloaded; skipping real weights test.")
        
    snapshots = list(cache_dir.glob("*/fastframes-s"))
    if not snapshots:
        pytest.skip("FastFrames-S snapshot directory not found.")
        
    ff_s_dir = snapshots[0]
    decoder_weights = ff_s_dir / "pixel_decoder.safetensors"
    refiner_weights = ff_s_dir / "kv_refiner.safetensors"
    
    if decoder_weights.exists():
        decoder = PixelDecoder(dim=1536)
        decoder.load_weights(str(decoder_weights))
        F, H, W = 1, 30, 52
        x = mx.zeros((1, F * H * W, 1536), dtype=mx.float32)
        e_mod = mx.zeros((1, 2, F, 1536), dtype=mx.float32)
        pixels = decoder(x, e_mod, (F, H, W))
        mx.eval(pixels)
        assert pixels.shape == (1, 4, 480, 832, 3)
        
    if refiner_weights.exists():
        refiner = KVRefinementNetwork(dim=1536, num_blocks=30, d_a=768)
        refiner.load_weights(str(refiner_weights))
        nK = mx.zeros((30, 10, 1536), dtype=mx.float32)
        nV = mx.zeros((30, 10, 1536), dtype=mx.float32)
        x0 = mx.zeros((1, 10, 1536), dtype=mx.float32)
        k_ref, v_ref = refiner(nK, nV, x0, t_refine=833.3333)
        mx.eval(k_ref, v_ref)
        assert k_ref.shape == (30, 10, 1536)
        assert v_ref.shape == (30, 10, 1536)


def test_pipeline_end_to_end_mock():
    """Validates full 2-frame generation loop and MP4 video encoding."""
    import tempfile
    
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
    refiner = KVRefinementNetwork(dim=cfg.dim, num_heads=cfg.num_heads, head_dim=cfg.head_dim, num_blocks=cfg.num_blocks, d_a=cfg.d_a, n_stem=1)
    decoder = PixelDecoder(dim=cfg.dim, pixel_patch_size=cfg.pixel_patch_size, out_dim=3, n_low_blocks=1, n_high_blocks=1)
    scheduler = FastFramesScheduler(num_inference_steps=2, shift=cfg.shift)
    
    pipeline = FastFramesPipeline(dit=dit, refiner=refiner, decoder=decoder, scheduler=scheduler, config=cfg)
    prompt_embeds = mx.zeros((1, 8, 4096), dtype=mx.float32)
    
    # 5 frames requires 2 latent frames (2 * 4 = 8 frames -> drop 3 -> 5 frames)
    frames = pipeline.generate_video(prompt_embeds, num_frames=5)
    mx.eval(frames)
    assert frames.shape == (5, 32, 32, 3)
    assert frames.dtype == mx.uint8
    
    # Test video export to tempfile
    with tempfile.NamedTemporaryFile(suffix=".mp4") as tmp:
        mp4_path = pipeline.export_video(frames, tmp.name, fps=16)
        assert Path(mp4_path).exists()
        assert Path(mp4_path).stat().st_size > 0


def test_causal_dit_load_weights():
    """Validates state dict mapping into CausalWanDiT parameters."""
    cfg = FastFramesConfig(dim=128, num_blocks=1, num_heads=4, head_dim=32, d_a=64)
    dit = CausalWanDiT(config=cfg)
    
    # Synthetic PyTorch state dict matching Wan format
    fake_state_dict = {
        "patch_embedding.weight": mx.ones((128, 16, 1, 2, 2)),
        "patch_embedding.bias": mx.ones((128,)),
        "blocks.0.modulation": mx.ones((1, 6, 128)) * 0.5,
        "blocks.0.self_attn.qkv.weight": mx.ones((384, 128)),
        "blocks.0.self_attn.qkv.bias": mx.zeros((384,)),
        "blocks.0.cross_attn.q.weight": mx.ones((128, 128)),
        "blocks.0.ffn.0.weight": mx.ones((8960, 128)),
        "head.head.weight": mx.ones((64, 128)),
    }
    
    dit.load_weights(fake_state_dict)
    assert dit.patch_embed.weight.shape == (128, 64)
    assert abs(dit.blocks[0].modulation[0, 0, 0].item() - 0.5) < 1e-5
    assert dit.blocks[0].self_attn.q.weight.shape == (128, 128)
    assert dit.blocks[0].self_attn.k.weight.shape == (128, 128)
    assert dit.blocks[0].self_attn.v.weight.shape == (128, 128)
    assert dit.head.head.weight.shape == (64, 128)


def test_video_schemas_validation():
    """Validates Video Generation Pydantic request and response schemas."""
    from tpm_mlx.schemas.video import (
        VideoGenerationRequest,
        VideoMetrics,
        VideoItem,
        VideoGenerationResponse,
        VideoTaskStatus,
    )
    
    req = VideoGenerationRequest(prompt="A kitten running in the garden", num_frames=81, fps=16)
    assert req.model == "PocketAiHub/Wan2.2-T2V-A14B-MLX"
    assert req.num_frames == 81
    assert req.fps == 16
    assert req.height == 480
    assert req.width == 832
    assert req.async_mode is False
    
    metrics = VideoMetrics(
        generation_time_s=12.5,
        fps_generated=6.48,
        total_frames=81,
        peak_memory_gb=5.8,
        resolution="832x480",
    )
    assert metrics.total_frames == 81
    assert metrics.fps_generated == 6.48
    
    resp = VideoGenerationResponse(
        created=1792000000,
        data=[VideoItem(video_url="/videos/test.mp4")],
        tpm_metrics=metrics,
    )
    assert resp.data[0].video_url == "/videos/test.mp4"
    
    task = VideoTaskStatus(
        task_id="task_vid_123",
        status="completed",
        progress=1.0,
        current_frame=21,
        total_frames=21,
        created=1792000000,
        prompt=req.prompt,
        data=resp.data,
        tpm_metrics=metrics,
    )
    assert task.status == "completed"
    assert task.progress == 1.0


def test_video_engine_and_api_mock():
    """Validates MLXVideoEngine and FastAPI video endpoints."""
    from unittest.mock import MagicMock, patch
    from fastapi.testclient import TestClient
    import tempfile
    from tpm_mlx.engine_video import MLXVideoEngine
    from tpm_mlx.schemas.video import VideoGenerationRequest
    from tpm_mlx.server import app
    from tpm_mlx import state
    
    # 1. Test engine directly with mock pipeline
    eng = MLXVideoEngine(model_id="apple/FastFrames-S")
    mock_pipeline = MagicMock()
    # Dummy uint8 video frames [5, 32, 32, 3]
    dummy_frames = mx.zeros((5, 32, 32, 3), dtype=mx.uint8)
    mock_pipeline.generate.return_value = dummy_frames
    
    def mock_export(frames, path, fps):
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(b"mock_mp4_bytes")
        return str(p)
        
    mock_pipeline.export_video.side_effect = mock_export
    eng.pipeline = mock_pipeline
    
    with tempfile.TemporaryDirectory() as tmp_dir:
        req = VideoGenerationRequest(model="apple/FastFrames-S", prompt="A cybernetic cat", num_frames=5, fps=16)
        resp = eng.generate(req, output_dir=tmp_dir, task_id="task_test_1")
        assert len(resp.data) == 1
        assert resp.data[0].video_url.startswith("/videos/")
        assert resp.tpm_metrics.total_frames == 5
        assert eng.tasks["task_test_1"].status == "completed"
        
    # 2. Test FastAPI route integration with TestClient
    with patch("tpm_mlx.state.get_or_load_video_engine", return_value=eng):
        client = TestClient(app)
        
        # Sync generation
        response = client.post(
            "/v1/video/generations",
            json={"model": "apple/FastFrames-S", "prompt": "A drone flyover", "num_frames": 5},
        )
        assert response.status_code == 200
        data = response.json()
        assert "data" in data
        assert data["data"][0]["video_url"].startswith("/videos/")
        assert data["tpm_metrics"]["total_frames"] == 5
        
        # Async generation
        async_resp = client.post(
            "/v1/video/generations?async=true",
            json={"model": "apple/FastFrames-S", "prompt": "A cinematic shot of mountains", "num_frames": 5},
        )
        assert async_resp.status_code == 202
        async_data = async_resp.json()
        task_id = async_data["task_id"]
        assert task_id.startswith("task_vid_")
        
        # Poll task
        task_status_resp = client.get(f"/v1/video/tasks/{task_id}")
        assert task_status_resp.status_code == 200
        
        # List tasks
        list_tasks_resp = client.get("/v1/video/tasks")
        assert list_tasks_resp.status_code == 200
        assert len(list_tasks_resp.json()) >= 1


def test_wan22_video_engine_and_api():
    """Validates Wan2.2 MoE model routing, resolution presets, and API integration."""
    from unittest.mock import MagicMock, patch
    from fastapi.testclient import TestClient
    import tempfile
    import numpy as np
    from tpm_mlx.engine_video import MLXVideoEngine, is_wan22_model, RESOLUTION_PRESETS
    from tpm_mlx.schemas.video import VideoGenerationRequest
    from tpm_mlx.server import app

    # 1. Test model identification
    assert is_wan22_model("PocketAiHub/Wan2.2-T2V-A14B-MLX") is True
    assert is_wan22_model("wan2.2") is True
    assert is_wan22_model("Wan2.2-14B") is True
    assert is_wan22_model("apple/FastFrames-S") is False

    # 2. Test resolution presets
    assert RESOLUTION_PRESETS["preview"] == (640, 368)
    assert RESOLUTION_PRESETS["480p"] == (832, 480)
    assert RESOLUTION_PRESETS["720p"] == (1280, 720)

    # 3. Test engine dispatch with mocked Wan22Pipeline
    eng = MLXVideoEngine(model_id="PocketAiHub/Wan2.2-T2V-A14B-MLX")
    mock_wan22 = MagicMock()
    dummy_frames = np.zeros((25, 368, 640, 3), dtype=np.uint8)
    mock_wan22.generate_t2v.return_value = dummy_frames
    eng.wan22_pipeline = mock_wan22

    with tempfile.TemporaryDirectory() as tmp_dir:
        req = VideoGenerationRequest(
            model="PocketAiHub/Wan2.2-T2V-A14B-MLX",
            prompt="Son Goku Super Saiyan",
            resolution="preview",
            num_frames=25,
            steps=10,
            guidance_scale=4.0,
            fps=16,
        )
        resp = eng.generate(req, output_dir=tmp_dir, task_id="task_wan22_test")
        assert len(resp.data) == 1
        assert resp.data[0].video_url.startswith("/videos/")
        assert resp.tpm_metrics.total_frames == 25
        assert resp.tpm_metrics.resolution == "640x368"
        assert eng.tasks["task_wan22_test"].status == "completed"

        # Verify Wan22 generate_t2v arguments
        mock_wan22.generate_t2v.assert_called_once()
        kwargs = mock_wan22.generate_t2v.call_args.kwargs
        assert kwargs["width"] == 640
        assert kwargs["height"] == 368
        assert kwargs["steps"] == 10
        assert kwargs["guide_scale"] == (4.0, 4.0)

    # 4. Test FastAPI client routing with Wan2.2
    with patch("tpm_mlx.state.get_or_load_video_engine", return_value=eng):
        client = TestClient(app)
        api_resp = client.post(
            "/v1/video/generations",
            json={
                "model": "PocketAiHub/Wan2.2-T2V-A14B-MLX",
                "prompt": "Son Goku Super Saiyan transformation",
                "resolution": "preview",
                "num_frames": 25,
            },
        )
        assert api_resp.status_code == 200
        data = api_resp.json()
        assert data["tpm_metrics"]["resolution"] == "640x368"
        assert data["tpm_metrics"]["total_frames"] == 25

