# Copyright © 2026 TPM-MLX Authors. All rights reserved.
# Licensed under the MIT License.

"""Configuration for FastFrames-S video generation on Apple Silicon."""

from dataclasses import dataclass
from typing import Sequence, Tuple


@dataclass(frozen=True)
class FastFramesConfig:
    """Numerical recipe and geometry configuration for Apple FastFrames models."""
    name: str = "FF-S"
    wan_model: str = "Wan2.1-T2V-1.3B"
    dim: int = 1536
    num_blocks: int = 30
    num_heads: int = 12
    head_dim: int = 128
    d_a: int = 768  # Refiner stem dimension
    
    # Denoising schedule
    first_frame_timesteps: Sequence[float] = (1000.0, 937.5, 833.3333129882812, 625.0)
    timesteps: Sequence[float] = (1000.0, 833.3333129882812)
    refine_timestep: float = 833.3333129882812
    shift: float = 5.0
    
    # Spatial & Temporal geometry
    fps: int = 16
    latent_size: Tuple[int, int] = (60, 104)      # (H_latent, W_latent) -> (30, 52) patches
    patch_size: Tuple[int, int, int] = (1, 2, 2)  # DiT token patch
    pixel_patch_size: Tuple[int, int, int] = (4, 16, 16) # Pixel decoder patch: (4 frames, 16x16 px)
    
    # Standard 5-second video: 21 latent frames * 4 = 84 frames -> drop 3 -> 81 frames
    num_latent_frames: int = 21
    num_pixel_frames: int = 81
    height: int = 480
    width: int = 832
    
    # Extended generation
    rolling_cache_frames: int = 16


# Standard FastFrames-S Preset
FF_S = FastFramesConfig()
