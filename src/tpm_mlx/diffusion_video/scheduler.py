# Copyright © 2026 TPM-MLX Authors. All rights reserved.
# Licensed under the MIT License.

"""Flow-matching noise scheduler for FastFrames 2-step video generation in native MLX."""

import mlx.core as mx
from typing import Sequence, Optional


class FastFramesScheduler:
    """Rectified-flow schedule x_t = (1 - sigma) x_0 + sigma * noise on Apple Silicon Metal.
    
    FastFrames-S utilizes a 2-step schedule shifted by shift=5.0:
      t=1000 (sigma=1.0) -> t=833.33 (sigma=0.8333) -> t=0 (sigma=0.0)
    """

    def __init__(self, num_inference_steps: int = 2, num_train_timesteps: int = 1000, shift: float = 5.0):
        self.num_train_timesteps = num_train_timesteps
        self.shift = shift
        self.set_timesteps(num_inference_steps)

    def set_timesteps(self, num_inference_steps: int = 2):
        """Constructs shifted sigma schedule."""
        # sigmas from 1.0 down to 0.0 (excluding the terminal 0.0)
        s = mx.linspace(1.0, 0.0, num_inference_steps + 1)[:-1]
        self.sigmas = (self.shift * s) / (1.0 + (self.shift - 1.0) * s)
        self.timesteps = self.sigmas * self.num_train_timesteps

    def _index(self, timestep: mx.array) -> mx.array:
        """Finds closest index on the discrete grid."""
        # timestep: scalar or 1D array
        t = mx.reshape(timestep, (-1,))
        diffs = mx.abs(self.timesteps[None, :] - t[:, None])
        return mx.argmin(diffs, axis=1)

    def step(self, model_output: mx.array, timestep: int | float | mx.array, sample: mx.array, to_final: bool = False) -> mx.array:
        """Executes a single flow-matching Euler step:
        
            sample_{next} = sample + model_output * (sigma_{next} - sigma_{curr})
        """
        if not isinstance(timestep, mx.array):
            timestep = mx.array([float(timestep)], dtype=mx.float32)
        idx = self._index(timestep)[0].item()
        
        sigma_curr = self.sigmas[idx].item()
        if to_final or (idx + 1 >= len(self.sigmas)):
            sigma_next = 0.0
        else:
            sigma_next = self.sigmas[idx + 1].item()
            
        dt = float(sigma_next - sigma_curr)
        return sample + model_output * dt

    def flow_to_x0(self, flow: mx.array, xt: mx.array, timestep: int | float | mx.array) -> mx.array:
        """Reconstructs x0 from current velocity flow: x0 = x_t - sigma_t * flow."""
        if not isinstance(timestep, mx.array):
            timestep = mx.array([float(timestep)], dtype=mx.float32)
        idx = self._index(timestep)[0].item()
        sigma = self.sigmas[idx].item()
        return xt - flow * sigma

    def add_noise(self, original_samples: mx.array, noise: mx.array, timestep: int | float | mx.array) -> mx.array:
        """Adds flow-matching noise: x_t = (1 - sigma) * x_0 + sigma * noise."""
        if not isinstance(timestep, mx.array):
            timestep = mx.array([float(timestep)], dtype=mx.float32)
        idx = self._index(timestep)[0].item()
        sigma = self.sigmas[idx].item()
        return (1.0 - sigma) * original_samples + sigma * noise
