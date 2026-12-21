# Copyright © 2026 TPM-MLX Authors. All rights reserved.
# Licensed under the MIT License.

"""FastFrames Pixel Decoder in native Apple Silicon MLX.

Directly maps DiT pre-head hidden states and time modulation into RGB video frames
in under 1 millisecond, replacing sluggish 3D VAE decoders.
"""

import math
from typing import Tuple, Optional
import mlx.core as mx
import mlx.nn as nn


def unpatchify_tokens(tokens: mx.array, grid_sizes: Tuple[int, int, int], patch_size: Tuple[int, int, int] = (4, 16, 16), out_dim: int = 3) -> mx.array:
    """Reconstructs RGB pixel frames from token grid.
    
    Args:
        tokens: Shape [B, F, H*W, prod(patch)*out_dim]
        grid_sizes: (F, H, W) e.g. (21, 30, 52)
        patch_size: (p_t, p_h, p_w) = (4, 16, 16)
        out_dim: 3 (RGB)
        
    Returns:
        pixels: Shape [B, F*p_t, H*p_h, W*p_w, out_dim] e.g. [B, 84, 480, 832, 3]
    """
    B = tokens.shape[0]
    F, H, W = grid_sizes
    p_t, p_h, p_w = patch_size
    
    # Reshape tokens into [B, F, H, W, p_t, p_h, p_w, out_dim]
    u = tokens.reshape(B, F, H, W, p_t, p_h, p_w, out_dim)
    # Permute to [B, F, p_t, H, p_h, W, p_w, out_dim]
    u = mx.transpose(u, (0, 1, 4, 2, 5, 3, 6, 7))
    # Reshape to [B, F * p_t, H * p_h, W * p_w, out_dim]
    pixels = u.reshape(B, F * p_t, H * p_h, W * p_w, out_dim)
    return pixels


def align_frames(pixels: mx.array, num_frames: int = 81) -> mx.array:
    """Drops leading temporal frames to align 84 generated frames with 81 target frames."""
    total_frames = pixels.shape[1]
    if total_frames < num_frames:
        raise ValueError(f"Pixel decoder produced {total_frames} < {num_frames} frames")
    return pixels[:, (total_frames - num_frames):]


class CausalDepthwiseConv3d(nn.Module):
    """Causal 3D Depthwise Convolution on Apple Silicon Metal.
    
    Operates on channels-last tensors [B, T, H, W, C] using 3 depthwise 2D convs across temporal offsets.
    """

    def __init__(self, dim: int, kernel_size: Tuple[int, int, int] = (3, 3, 3)):
        super().__init__()
        self.dim = dim
        self.kernel_size = kernel_size
        k_t, k_h, k_w = kernel_size
        
        # Depthwise weights: [dim, k_t, k_h, k_w, 1]
        self.weight = mx.zeros((dim, k_t, k_h, k_w, 1), dtype=mx.float32)
        self.bias = mx.zeros((dim,), dtype=mx.float32)

    def __call__(self, x: mx.array) -> mx.array:
        """Forward pass for [B, T, H, W, C] input with left-only causal temporal padding."""
        B, T, H, W, C = x.shape
        # Pad temporal dimension: 2 on left (past), 0 on right (future)
        x_pad = mx.pad(x, [(0, 0), (2, 0), (0, 0), (0, 0), (0, 0)])
        
        y_slices = []
        for t in range(T):
            yt = mx.zeros((B, H, W, C), dtype=x.dtype)
            for dt in range(3):
                # dt=0 is oldest past frame (t-2), dt=1 is (t-1), dt=2 is current (t)
                xt_slice = x_pad[:, t + dt, :, :, :]
                wt_slice = self.weight[:, dt, :, :, :]  # [dim, k_h, k_w, 1]
                conv2d_out = mx.conv_general(xt_slice, wt_slice, padding=1, groups=C)
                yt = yt + conv2d_out
            yt = yt + self.bias
            y_slices.append(yt)
            
        return mx.stack(y_slices, axis=1)


class CausalResDWBlock3d(nn.Module):
    """Causal depthwise conv -> LayerNorm -> Pointwise MLP with residual connection."""

    def __init__(self, dim: int, ffn_mult: int = 4):
        super().__init__()
        self.dw = CausalDepthwiseConv3d(dim, kernel_size=(3, 3, 3))
        self.norm = nn.LayerNorm(dim, eps=1e-6)
        self.pw1 = nn.Linear(dim, dim * ffn_mult)
        self.pw2 = nn.Linear(dim * ffn_mult, dim)

    def __call__(self, x: mx.array) -> mx.array:
        # Depthwise conv -> Norm -> Pointwise MLP (1x1x1 conv)
        h = self.dw(x)
        h = self.norm(h)
        h = nn.gelu(self.pw1(h))
        h = self.pw2(h)
        return x + h


class PixelDecoder(nn.Module):
    """FastFrames Causal ConvNeXt Pixel Decoder.
    
    Maps pre-head hidden states [B, F*H*W, dim] to RGB frames [B, F*4, 480, 832, 3].
    """

    def __init__(
        self,
        dim: int = 1536,
        pixel_patch_size: Tuple[int, int, int] = (4, 16, 16),
        out_dim: int = 3,
        n_low_blocks: int = 2,
        n_high_blocks: int = 1,
        ffn_mult: int = 4,
        eps: float = 1e-6,
    ):
        super().__init__()
        self.dim = dim
        self.out_dim = out_dim
        self.patch_size = pixel_patch_size
        
        # AdaLN normalization and time modulation
        self.norm = nn.LayerNorm(dim, eps=eps, affine=False)
        self.modulation = mx.zeros((1, 2, dim), dtype=mx.float32)
        
        # Entry layers
        self.entry_norm = nn.LayerNorm(dim, eps=eps)
        self.entry_pw = nn.Linear(dim, dim)
        
        # ConvNeXt 3D stacks
        self.conv_low = [CausalResDWBlock3d(dim, ffn_mult=ffn_mult) for _ in range(n_low_blocks)]
        self.conv_high = [CausalResDWBlock3d(dim, ffn_mult=ffn_mult) for _ in range(n_high_blocks)]
        
        # Linear unpatchify projection: 1536 -> 4 * 16 * 16 * 3 = 3072
        out_channels = math.prod(pixel_patch_size) * out_dim
        self.fc_out = nn.Linear(dim, out_channels)

    def __call__(self, x: mx.array, e_mod: mx.array, grid_sizes: Tuple[int, int, int]) -> mx.array:
        """Decodes latent features to RGB pixels.
        
        Args:
            x: DiT pre-head hidden states [B, F*L, dim]
            e_mod: Timestep modulation embeddings [B, F, 1, dim]
            grid_sizes: (F, H, W) e.g. (21, 30, 52)
        """
        B = x.shape[0]
        F, H, W = grid_sizes
        L = H * W
        
        # Time modulation shift & scale
        mod_expanded = self.modulation[:, :, None, :] + e_mod  # [B, 2, F, dim]
        shift = mod_expanded[:, 0, :, None, :]  # [B, F, 1, dim]
        scale = mod_expanded[:, 1, :, None, :]  # [B, F, 1, dim]
        
        # AdaLN modulation
        h = self.norm(x).reshape(B, F, L, self.dim)
        h = h * (1.0 + scale) + shift  # [B, F, L, dim]
        
        # Reshape to spatial video volume [B, F, H, W, dim]
        value = h.reshape(B, F, H, W, self.dim)
        value = self.entry_pw(self.entry_norm(value))
        
        # Pass through ConvNeXt blocks
        for block in self.conv_low:
            value = block(value)
        for block in self.conv_high:
            value = block(value)
            
        # Linear projection to unpatchify channels
        # value: [B, F, H, W, dim] -> tokens: [B, F, H*W, 3072]
        tokens = self.fc_out(value.reshape(B, F, L, self.dim))
        
        # Unpatchify into pixels [B, F*4, 480, 832, 3] in range [-1, 1]
        pixels = unpatchify_tokens(tokens, grid_sizes, self.patch_size, self.out_dim)
        return pixels

    def load_weights(self, safetensors_path: str):
        """Loads and maps PyTorch safetensors into MLX layers."""
        import safetensors.torch as st
        with st.safe_open(safetensors_path, framework="pt") as f:
            weights = {k: f.get_tensor(k) for k in f.keys()}
            
        # Modulation parameter
        if "modulation" in weights:
            self.modulation = mx.array(weights["modulation"].numpy())
            
        # Entry norm and pointwise
        if "entry_norm.weight" in weights:
            self.entry_norm.weight = mx.array(weights["entry_norm.weight"].numpy())
            self.entry_norm.bias = mx.array(weights["entry_norm.bias"].numpy())
        if "entry_pw.weight" in weights:
            # PyTorch 1x1x1 conv [dim, dim, 1, 1, 1] -> MLX Linear [dim, dim]
            self.entry_pw.weight = mx.array(weights["entry_pw.weight"].squeeze().numpy())
            self.entry_pw.bias = mx.array(weights["entry_pw.bias"].numpy())
            
        # Conv blocks loader
        def load_block(block: CausalResDWBlock3d, prefix: str):
            # Depthwise conv weight: PT [dim, 1, 3, 3, 3] -> MLX [dim, 3, 3, 3, 1]
            dw_w = weights[f"{prefix}.dw.weight"].squeeze(1).numpy()
            block.dw.weight = mx.array(dw_w[..., None])
            block.dw.bias = mx.array(weights[f"{prefix}.dw.bias"].numpy())
            
            # Norm
            block.norm.weight = mx.array(weights[f"{prefix}.norm.weight"].numpy())
            block.norm.bias = mx.array(weights[f"{prefix}.norm.bias"].numpy())
            
            # PW1: [dim*4, dim, 1, 1, 1] -> MLX Linear [dim*4, dim]
            block.pw1.weight = mx.array(weights[f"{prefix}.pw1.weight"].squeeze().numpy())
            block.pw1.bias = mx.array(weights[f"{prefix}.pw1.bias"].numpy())
            
            # PW2: [dim, dim*4, 1, 1, 1] -> MLX Linear [dim, dim*4]
            block.pw2.weight = mx.array(weights[f"{prefix}.pw2.weight"].squeeze().numpy())
            block.pw2.bias = mx.array(weights[f"{prefix}.pw2.bias"].numpy())

        for i, block in enumerate(self.conv_low):
            load_block(block, f"conv_low.{i}")
        for i, block in enumerate(self.conv_high):
            load_block(block, f"conv_high.{i}")
            
        # FC out: PT [3072, 1536] -> MLX Linear [3072, 1536]
        if "fc_out.weight" in weights:
            self.fc_out.weight = mx.array(weights["fc_out.weight"].numpy())
            self.fc_out.bias = mx.array(weights["fc_out.bias"].numpy())
