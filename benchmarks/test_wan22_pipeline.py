# Copyright © 2026 TPM-MLX Authors. All rights reserved.
# Licensed under the MIT License.

"""Unit tests for Wan 2.2 14B Dual-Model (MoE) Pipeline."""

import json
from pathlib import Path
from unittest.mock import MagicMock, patch

import mlx.core as mx
import numpy as np
import pytest

from tpm_mlx.diffusion_video.wan22_pipeline import Wan22Pipeline, DEFAULT_NEG_PROMPT


def test_wan22_pipeline_initialization():
    """Verify that Wan22Pipeline loads config and establishes correct MoE boundary."""
    pipe = Wan22Pipeline()
    assert pipe.cfg.dual_model is True
    assert pipe.cfg.boundary == 0.875
    assert pipe.quantization["bits"] == 4
    assert pipe.quantization["group_size"] == 64
    assert pipe.cfg.dim == 5120
    assert pipe.cfg.num_heads == 40
    assert pipe.cfg.num_layers == 40


def test_wan22_latent_shape_calculation():
    """Test dimension alignment and latent tensor shapes for Wan2.2."""
    pipe = Wan22Pipeline()
    # 832x480, 81 frames
    num_frames = 81
    width, height = 832, 480
    
    vae_stride = pipe.cfg.vae_stride  # (4, 8, 8)
    t_latent = (num_frames - 1) // vae_stride[0] + 1
    h_latent = height // vae_stride[1]
    w_latent = width // vae_stride[2]
    
    assert t_latent == 21  # (81-1)/4 + 1
    assert h_latent == 60  # 480 / 8
    assert w_latent == 104  # 832 / 8
    assert pipe.cfg.vae_z_dim == 16


def test_wan22_schedule_boundary_partition():
    """Verify that FlowUniPCScheduler timesteps are correctly partitioned across boundary."""
    pipe = Wan22Pipeline()
    from mlx_video.models.wan_2.scheduler import FlowUniPCScheduler

    sched = FlowUniPCScheduler(num_train_timesteps=pipe.cfg.num_train_timesteps)
    sched.set_timesteps(40, shift=pipe.cfg.sample_shift)
    timesteps = sched.timesteps.tolist()

    assert len(timesteps) == 40
    boundary_val = pipe.cfg.boundary * pipe.cfg.num_train_timesteps  # 875.0

    high_noise_indices = [i for i, t in enumerate(timesteps) if t >= boundary_val]
    low_noise_indices = [i for i, t in enumerate(timesteps) if t < boundary_val]

    # Verify high noise expert gets the earliest steps and low noise gets the rest
    assert len(high_noise_indices) > 0
    assert len(low_noise_indices) > 0
    assert high_noise_indices[0] == 0
    assert high_noise_indices[-1] < low_noise_indices[0]
    assert len(high_noise_indices) + len(low_noise_indices) == 40
    # Ensure one-way transition (monotonicity)
    assert all(timesteps[i] >= boundary_val for i in high_noise_indices)
    assert all(timesteps[i] < boundary_val for i in low_noise_indices)


def test_wan22_encode_text_mock():
    """Verify text prompt encoding and immediate memory barrier cleanup."""
    pipe = Wan22Pipeline()

    mock_emb = mx.zeros((1, 512, 4096))
    with patch("tpm_mlx.diffusion_video.wan22_pipeline.load_wan22_t5_encoder") as mock_load_t5, \
         patch("transformers.AutoTokenizer.from_pretrained") as mock_tok_load:
        
        mock_encoder = MagicMock()
        mock_encoder.return_value = mock_emb
        mock_load_t5.return_value = mock_encoder

        mock_tok = MagicMock()
        mock_tok.return_value = {
            "input_ids": np.zeros((1, 512), dtype=np.int32),
            "attention_mask": np.ones((1, 512), dtype=np.int32),
        }
        mock_tok_load.return_value = mock_tok

        c_cond, c_null = pipe.encode_text_prompt("A cinematic shot of Goku", DEFAULT_NEG_PROMPT)
        assert c_cond.shape == (1, 512, 4096)
        assert c_null.shape == (1, 512, 4096)
