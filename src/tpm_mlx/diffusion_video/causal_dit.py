# Copyright © 2026 TPM-MLX Authors. All rights reserved.
# Licensed under the MIT License.

"""Causal Diffusion Transformer (CausalWanDiT) in native Apple Silicon MLX.

Implements the frame-wise autoregressive Wan 2.1 1.3B backbone with pre-allocated
rolling Key-Value cache for interactive, constant-memory video generation.
"""

import math
from pathlib import Path
from typing import Tuple, Sequence, Optional, List, Dict
import mlx.core as mx
import mlx.nn as nn

from tpm_mlx.diffusion_video.config import FastFramesConfig, FF_S


def sinusoidal_embedding_1d(dim: int, position: mx.array) -> mx.array:
    """1D Sinusoidal positional embedding."""
    half = dim // 2
    pos = position.astype(mx.float32)
    div = mx.arange(half, dtype=mx.float32) / float(half)
    omega = mx.power(10000.0, -div)
    sinusoid = pos[:, None] * omega[None, :]
    return mx.concatenate([mx.cos(sinusoid), mx.sin(sinusoid)], axis=-1)


class WanRMSNorm(nn.Module):
    """Root Mean Square Layer Normalization for QK attention projections."""

    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = mx.ones((dim,), dtype=mx.float32)

    def __call__(self, x: mx.array) -> mx.array:
        variance = mx.mean(mx.square(x), axis=-1, keepdims=True)
        return x * mx.rsqrt(variance + self.eps) * self.weight


def precompute_rope_freqs(max_seq_len: int, dim: int, theta: float = 10000.0) -> Tuple[mx.array, mx.array]:
    """Precomputes 1D RoPE cosine and sine tables."""
    half = dim // 2
    div = mx.arange(0, dim, 2, dtype=mx.float32) / float(dim)
    freqs = mx.arange(max_seq_len, dtype=mx.float32)[:, None] * mx.power(theta, -div)[None, :]
    cos = mx.cos(freqs)
    sin = mx.sin(freqs)
    return cos, sin


def causal_rope_apply_real(x: mx.array, start_frame: int, h: int, w: int, cos_tables: Tuple[mx.array, mx.array, mx.array], sin_tables: Tuple[mx.array, mx.array, mx.array]) -> mx.array:
    """Applies 3D RoPE (temporal, vertical, horizontal) to tokens [B, S, num_heads, head_dim]."""
    # Head dim is split into [dim_t, dim_h, dim_w]
    B, S, num_heads, head_dim = x.shape
    half = head_dim // 2
    c_t = half - 2 * (half // 3)
    c_h = half // 3
    c_w = half // 3
    
    cos_t, cos_v, cos_h = cos_tables
    sin_t, sin_v, sin_h = sin_tables
    
    # Broadcast across spatial grid (h, w)
    ct_slice = cos_t[start_frame:start_frame + 1, :c_t].reshape(1, c_t)
    st_slice = sin_t[start_frame:start_frame + 1, :c_t].reshape(1, c_t)
    
    cv_slice = cos_v[:h, :c_h].reshape(h, 1, c_h)
    sv_slice = sin_v[:h, :c_h].reshape(h, 1, c_h)
    
    ch_slice = cos_h[:w, :c_w].reshape(1, w, c_w)
    sh_slice = sin_h[:w, :c_w].reshape(1, w, c_w)
    
    # Combine spatial grids into sequence length S = H * W
    cv_grid = mx.broadcast_to(cv_slice, (h, w, c_h)).reshape(S, c_h)
    sv_grid = mx.broadcast_to(sv_slice, (h, w, c_h)).reshape(S, c_h)
    
    ch_grid = mx.broadcast_to(ch_slice, (h, w, c_w)).reshape(S, c_w)
    sh_grid = mx.broadcast_to(sh_slice, (h, w, c_w)).reshape(S, c_w)
    
    ct_grid = mx.broadcast_to(ct_slice, (S, c_t))
    st_grid = mx.broadcast_to(st_slice, (S, c_t))
    
    cos_3d = mx.concatenate([ct_grid, cv_grid, ch_grid], axis=-1)  # [S, half]
    sin_3d = mx.concatenate([st_grid, sv_grid, sh_grid], axis=-1)  # [S, half]
    
    # Apply rotation: [B, S, num_heads, half, 2]
    x_pairs = x.reshape(B, S, num_heads, half, 2)
    real = x_pairs[..., 0]
    imag = x_pairs[..., 1]
    
    cos_b = cos_3d[None, :, None, :]
    sin_b = sin_3d[None, :, None, :]
    
    rot_real = real * cos_b - imag * sin_b
    rot_imag = real * sin_b + imag * cos_b
    
    rot = mx.stack([rot_real, rot_imag], axis=-1)
    return rot.reshape(B, S, num_heads, head_dim)


class WanSelfAttention(nn.Module):
    """Self-attention with per-head QK normalization and pre-allocated rolling KV cache writes."""

    def __init__(self, dim: int = 1536, num_heads: int = 12, head_dim: int = 128, qk_norm: bool = True):
        super().__init__()
        self.dim = dim
        self.num_heads = num_heads
        self.head_dim = head_dim
        self.scale = 1.0 / math.sqrt(head_dim)
        
        self.q = nn.Linear(dim, dim)
        self.k = nn.Linear(dim, dim)
        self.v = nn.Linear(dim, dim)
        self.o = nn.Linear(dim, dim)
        
        self.qk_norm = qk_norm
        if qk_norm:
            self.norm_q = WanRMSNorm(dim)
            self.norm_k = WanRMSNorm(dim)

    def __call__(self, x: mx.array, frame: int, cache: Dict[str, mx.array], rope_tables: Tuple, h: int, w: int) -> mx.array:
        # x: [B, S, dim]
        B, S, dim = x.shape
        q = self.q(x)
        k = self.k(x)
        v = self.v(x)
        
        if self.qk_norm:
            q = self.norm_q(q)
            k = self.norm_k(k)
            
        q = q.reshape(B, S, self.num_heads, self.head_dim)
        k = k.reshape(B, S, self.num_heads, self.head_dim)
        v = v.reshape(B, S, self.num_heads, self.head_dim)
        
        # Apply 3D Causal RoPE
        cos_tables, sin_tables = rope_tables
        q = causal_rope_apply_real(q, start_frame=frame, h=h, w=w, cos_tables=cos_tables, sin_tables=sin_tables)
        k = causal_rope_apply_real(k, start_frame=frame, h=h, w=w, cos_tables=cos_tables, sin_tables=sin_tables)
        
        # Write into rolling KV cache slot [start:end]
        start = frame * S
        end = (frame + 1) * S
        cache["k"][:, start:end] = k
        cache["v"][:, start:end] = v
        
        # Causal attention over all frames up to end: [B, num_heads, S_curr, S_total]
        q_proj = q.transpose(0, 2, 1, 3)  # [B, H, S, D]
        k_hist = cache["k"][:, :end].transpose(0, 2, 1, 3)  # [B, H, total_tokens, D]
        v_hist = cache["v"][:, :end].transpose(0, 2, 1, 3)  # [B, H, total_tokens, D]
        
        attn = mx.fast.scaled_dot_product_attention(q_proj, k_hist, v_hist, scale=self.scale)
        attn = attn.transpose(0, 2, 1, 3).reshape(B, S, dim)
        return self.o(attn)


class WanCrossAttention(nn.Module):
    """Text conditioning cross-attention with pre-computed text context cache."""

    def __init__(self, dim: int = 1536, num_heads: int = 12, head_dim: int = 128, qk_norm: bool = True):
        super().__init__()
        self.dim = dim
        self.num_heads = num_heads
        self.head_dim = head_dim
        self.scale = 1.0 / math.sqrt(head_dim)
        
        self.q = nn.Linear(dim, dim)
        self.k = nn.Linear(dim, dim)
        self.v = nn.Linear(dim, dim)
        self.o = nn.Linear(dim, dim)
        
        self.qk_norm = qk_norm
        if qk_norm:
            self.norm_q = WanRMSNorm(dim)
            self.norm_k = WanRMSNorm(dim)

    def text_kv(self, context: mx.array) -> Tuple[mx.array, mx.array]:
        """Projects text embeddings once per video generation run: [B, text_len, dim]."""
        B, L, _ = context.shape
        k = self.k(context)
        if self.qk_norm:
            k = self.norm_k(k)
        v = self.v(context)
        k = k.reshape(B, L, self.num_heads, self.head_dim).transpose(0, 2, 1, 3)
        v = v.reshape(B, L, self.num_heads, self.head_dim).transpose(0, 2, 1, 3)
        return k, v

    def __call__(self, x: mx.array, text_kv: Tuple[mx.array, mx.array]) -> mx.array:
        # x: [B, S, dim], text_kv: (k_text, v_text) [B, H, text_len, D]
        B, S, dim = x.shape
        q = self.q(x)
        if self.qk_norm:
            q = self.norm_q(q)
        q = q.reshape(B, S, self.num_heads, self.head_dim).transpose(0, 2, 1, 3)
        k_text, v_text = text_kv
        
        attn = mx.fast.scaled_dot_product_attention(q, k_text, v_text, scale=self.scale)
        attn = attn.transpose(0, 2, 1, 3).reshape(B, S, dim)
        return self.o(attn)


class CausalWanAttentionBlock(nn.Module):
    """Full causal transformer block with self-attention, cross-attention, FFN, and AdaLN."""

    def __init__(self, dim: int = 1536, ffn_dim: int = 8960, num_heads: int = 12, head_dim: int = 128, qk_norm: bool = True, eps: float = 1e-6):
        super().__init__()
        self.dim = dim
        self.norm1 = nn.LayerNorm(dim, eps=eps, affine=False)
        self.self_attn = WanSelfAttention(dim, num_heads, head_dim, qk_norm)
        self.norm3 = nn.LayerNorm(dim, eps=eps)
        self.cross_attn = WanCrossAttention(dim, num_heads, head_dim, qk_norm)
        self.norm2 = nn.LayerNorm(dim, eps=eps, affine=False)
        
        self.ffn_0 = nn.Linear(dim, ffn_dim)
        self.ffn_2 = nn.Linear(ffn_dim, dim)
        self.modulation = mx.zeros((1, 6, dim), dtype=mx.float32)

    def __call__(self, x: mx.array, e: mx.array, frame: int, cache: Dict[str, mx.array], text_kv: Tuple[mx.array, mx.array], rope_tables: Tuple, h: int, w: int) -> mx.array:
        # x: [B, S, dim], e: [B, 6, dim] per-frame AdaLN vector
        # AdaLN modulation vectors
        mod = self.modulation + e  # [B, 6, dim]
        sh1 = mod[:, 0:1, :]
        sc1 = mod[:, 1:2, :]
        g1  = mod[:, 2:3, :]
        sh2 = mod[:, 3:4, :]
        sc2 = mod[:, 4:5, :]
        g2  = mod[:, 5:6, :]
        
        # Self-attention branch
        h_norm1 = self.norm1(x) * (1.0 + sc1) + sh1
        y = self.self_attn(h_norm1, frame=frame, cache=cache, rope_tables=rope_tables, h=h, w=w)
        x = x + y * g1
        
        # Cross-attention branch
        x = x + self.cross_attn(self.norm3(x), text_kv=text_kv)
        
        # Feed-forward branch
        h_norm2 = self.norm2(x) * (1.0 + sc2) + sh2
        ffn_out = self.ffn_2(nn.gelu(self.ffn_0(h_norm2)))
        x = x + ffn_out * g2
        return x


class CausalHead(nn.Module):
    """Output projection head mapping pre-head hidden states to latent channels."""

    def __init__(self, dim: int = 1536, out_dim: int = 16, patch_size: Tuple[int, int, int] = (1, 2, 2)):
        super().__init__()
        self.dim = dim
        self.norm = nn.LayerNorm(dim, eps=1e-6, affine=False)
        self.modulation = mx.zeros((1, 2, dim), dtype=mx.float32)
        out_channels = out_dim * patch_size[0] * patch_size[1] * patch_size[2]  # 16 * 1 * 2 * 2 = 64
        self.head = nn.Linear(dim, out_channels)

    def __call__(self, x: mx.array, e_head: mx.array) -> mx.array:
        # x: [B, S, dim], e_head: [B, 1, 1, dim]
        e = e_head.reshape(x.shape[0], 1, self.dim)
        shift = self.modulation[:, 0:1, :] + e
        scale = self.modulation[:, 1:2, :] + e
        h = self.norm(x) * (1.0 + scale) + shift
        return self.head(h)


class CausalWanDiT(nn.Module):
    """Full 30-layer Causal Wan 2.1 1.3B Diffusion Transformer in MLX."""

    def __init__(self, config: FastFramesConfig = FF_S):
        super().__init__()
        self.config = config
        dim = config.dim
        self.dim = dim
        self.num_layers = config.num_blocks
        self.num_heads = config.num_heads
        self.head_dim = config.head_dim
        
        # Patch embedding: maps [B, S, 16 * 1 * 2 * 2 = 64] -> [B, S, dim]
        in_channels = 16 * 1 * 2 * 2
        self.patch_embed = nn.Linear(in_channels, dim)
        
        # Text embedding projection: UMT5-XXL 4096 -> 1536
        self.text_embed_0 = nn.Linear(4096, dim)
        self.text_embed_2 = nn.Linear(dim, dim)
        
        # Timestep embeddings: 256 -> 1536 -> 1536 * 6
        self.time_embed_0 = nn.Linear(256, dim)
        self.time_embed_2 = nn.Linear(dim, dim)
        self.time_proj = nn.Linear(dim, dim * 6)
        
        # 30 Transformer blocks
        self.blocks = [
            CausalWanAttentionBlock(dim=dim, ffn_dim=8960, num_heads=self.num_heads, head_dim=self.head_dim)
            for _ in range(self.num_layers)
        ]
        
        # Output Head
        self.head = CausalHead(dim=dim, out_dim=16, patch_size=(1, 2, 2))
        
        # Precompute RoPE tables for 480x832 resolution: H=30, W=52
        max_t = 64
        max_h = 60
        max_w = 104
        cos_t, sin_t = precompute_rope_freqs(max_t, self.head_dim)
        cos_v, sin_v = precompute_rope_freqs(max_h, self.head_dim)
        cos_h, sin_h = precompute_rope_freqs(max_w, self.head_dim)
        self.rope_tables = ((cos_t, cos_v, cos_h), (sin_t, sin_v, sin_h))

    def time_conditioning(self, t: float | mx.array) -> Tuple[mx.array, mx.array]:
        """Embeds scalar timestep into 6-channel block modulation and head modulation."""
        if not isinstance(t, mx.array):
            t = mx.array([float(t)], dtype=mx.float32)
        emb = sinusoidal_embedding_1d(256, mx.reshape(t, (-1,)))
        h = nn.silu(self.time_embed_0(emb))
        e = self.time_embed_2(h)  # [1, dim]
        
        e_proj = self.time_proj(nn.silu(e))  # [1, 6 * dim]
        e_blocks = e_proj.reshape(1, 6, self.dim)
        e_head = e.reshape(1, 1, 1, self.dim)
        return e_blocks, e_head

    def project_text(self, prompt_embeds: mx.array) -> List[Tuple[mx.array, mx.array]]:
        """Projects UMT5 prompt embeddings once and pre-computes per-layer text cross-attention K/V."""
        # prompt_embeds: [B, text_len, 4096]
        h = nn.gelu(self.text_embed_0(prompt_embeds))
        context = self.text_embed_2(h)  # [B, text_len, dim]
        
        caches = []
        for block in self.blocks:
            k, v = block.cross_attn.text_kv(context)
            caches.append((k, v))
        return caches

    def allocate_kv_cache(self, max_frames: int = 21, tokens_per_frame: int = 1560) -> List[Dict[str, mx.array]]:
        """Pre-allocates contiguous memory for all 30 layers in Apple Silicon Unified Memory."""
        total_tokens = max_frames * tokens_per_frame
        shape = (1, total_tokens, self.num_heads, self.head_dim)
        return [
            {"k": mx.zeros(shape, dtype=mx.bfloat16), "v": mx.zeros(shape, dtype=mx.bfloat16)}
            for _ in range(self.num_layers)
        ]

    def forward_frame(
        self,
        latent_frame: mx.array,
        t: float | mx.array,
        frame: int,
        caches: List[Dict[str, mx.array]],
        text_kvs: List[Tuple[mx.array, mx.array]],
        h: int = 30,
        w: int = 52,
    ) -> Tuple[mx.array, mx.array, mx.array]:
        """Denoises a single frame against the rolling KV cache.
        
        Args:
            latent_frame: [B, 1, 16, H_lat=60, W_lat=104]
            t: Scalar timestep e.g. 1000.0 or 833.33
            frame: Integer frame index (0, 1, 2, ..., 20)
            caches: List of 30 rolling KV cache dicts
            text_kvs: List of 30 pre-projected text conditioning K/Vs
            
        Returns:
            v_pred: Velocity flow prediction for this frame [B, 1, 16, 60, 104]
            pre_head_hidden: Pre-head hidden state for instant PixelDecoder [B, S, dim]
            e_head: Time embedding for PixelDecoder [B, 1, 1, dim]
        """
        B, _, C, H_lat, W_lat = latent_frame.shape
        # Patch embedding: spatial 2x2 downsampling to (30, 52) tokens
        # Reshape [B, 16, H_lat//2, 2, W_lat//2, 2] -> [B, 30*52, 64]
        x_patches = latent_frame.reshape(B, C, H_lat // 2, 2, W_lat // 2, 2)
        x_patches = mx.transpose(x_patches, (0, 2, 4, 1, 3, 5))
        S = (H_lat // 2) * (W_lat // 2)  # 30 * 52 = 1560
        x_tokens = x_patches.reshape(B, S, C * 4)
        
        # Patch embedding projection
        x = self.patch_embed(x_tokens)  # [B, S, dim]
        
        # Timestep modulation
        e_blocks, e_head = self.time_conditioning(t)
        
        # Pass through 30 transformer layers
        for layer_idx, block in enumerate(self.blocks):
            x = block(
                x,
                e=e_blocks,
                frame=frame,
                cache=caches[layer_idx],
                text_kv=text_kvs[layer_idx],
                rope_tables=self.rope_tables,
                h=h,
                w=w,
            )
            
        pre_head_hidden = x  # Preserved for PixelDecoder
        
        # Output head projection -> 64 latent channels
        head_tokens = self.head(x, e_head)  # [B, S, 64]
        
        # Unpatchify back to [B, 1, 16, H_lat, W_lat]
        v_pred = head_tokens.reshape(B, H_lat // 2, W_lat // 2, C, 2, 2)
        v_pred = mx.transpose(v_pred, (0, 3, 1, 4, 2, 5))
        v_pred = v_pred.reshape(B, 1, C, H_lat, W_lat)
        return v_pred, pre_head_hidden, e_head

    def load_weights(self, checkpoint_path: str | Path | dict):
        """Loads and maps PyTorch safetensors or pickle state dict into MLX parameters."""
        if isinstance(checkpoint_path, dict):
            raw_weights = checkpoint_path
        else:
            path = Path(checkpoint_path)
            if path.name.endswith(".safetensors.index.json"):
                import json
                from safetensors.torch import load_file
                index_data = json.loads(path.read_text())
                raw_weights = {}
                for fn in sorted(set(index_data["weight_map"].values())):
                    raw_weights.update(load_file(str(path.parent / fn)))
            elif path.suffix == ".safetensors":
                import safetensors.torch as st
                with st.safe_open(str(path), framework="pt") as f:
                    raw_weights = {k: f.get_tensor(k) for k in f.keys()}
            else:
                import torch
                raw_weights = torch.load(str(path), map_location="cpu", mmap=True, weights_only=True)
                if isinstance(raw_weights, dict) and "state_dict" in raw_weights:
                    raw_weights = raw_weights["state_dict"]
                elif isinstance(raw_weights, dict) and "ema" in raw_weights:
                    raw_weights = raw_weights["ema"]

        prefixes = ("model.diffusion_model.", "diffusion_model.", "model._fsdp_wrapped_module.", "_fsdp_wrapped_module.", "model.")
        def _strip(k):
            for p in prefixes:
                if k.startswith(p):
                    return k[len(p):]
            return k

        weights = {_strip(k): v for k, v in raw_weights.items()}

        def _to_mlx(t):
            if isinstance(t, mx.array):
                return t
            import torch
            if isinstance(t, torch.Tensor):
                return mx.array(t.detach().float().numpy())
            import numpy as np
            return mx.array(np.array(t, dtype=np.float32))

        # Patch embedding
        if "patch_embedding.weight" in weights:
            w = weights["patch_embedding.weight"]
            if len(w.shape) > 2:
                w = w.reshape(w.shape[0], -1)
            self.patch_embed.weight = _to_mlx(w)
        if "patch_embedding.bias" in weights:
            self.patch_embed.bias = _to_mlx(weights["patch_embedding.bias"])

        # Text embedding
        if "text_embedding.0.weight" in weights:
            self.text_embed_0.weight = _to_mlx(weights["text_embedding.0.weight"])
            self.text_embed_0.bias = _to_mlx(weights["text_embedding.0.bias"])
        if "text_embedding.2.weight" in weights:
            self.text_embed_2.weight = _to_mlx(weights["text_embedding.2.weight"])
            self.text_embed_2.bias = _to_mlx(weights["text_embedding.2.bias"])

        # Time embedding
        if "time_embedding.0.weight" in weights:
            self.time_embed_0.weight = _to_mlx(weights["time_embedding.0.weight"])
            self.time_embed_0.bias = _to_mlx(weights["time_embedding.0.bias"])
        if "time_embedding.2.weight" in weights:
            self.time_embed_2.weight = _to_mlx(weights["time_embedding.2.weight"])
            self.time_embed_2.bias = _to_mlx(weights["time_embedding.2.bias"])

        # Time projection
        for tp_key in ("time_projection.1.weight", "time_projection.weight", "time_proj.weight"):
            if tp_key in weights:
                self.time_proj.weight = _to_mlx(weights[tp_key])
                b_key = tp_key.replace("weight", "bias")
                if b_key in weights:
                    self.time_proj.bias = _to_mlx(weights[b_key])
                break

        # Transformer blocks
        for i, block in enumerate(self.blocks):
            p = f"blocks.{i}."
            if f"{p}modulation" in weights:
                block.modulation = _to_mlx(weights[f"{p}modulation"])

            # Self-attention
            sa_p = f"{p}self_attn."
            if f"{sa_p}qkv.weight" in weights:
                qkv_w = _to_mlx(weights[f"{sa_p}qkv.weight"])
                q_w, k_w, v_w = mx.split(qkv_w, 3, axis=0)
                block.self_attn.q.weight = q_w
                block.self_attn.k.weight = k_w
                block.self_attn.v.weight = v_w
                if f"{sa_p}qkv.bias" in weights:
                    qkv_b = _to_mlx(weights[f"{sa_p}qkv.bias"])
                    q_b, k_b, v_b = mx.split(qkv_b, 3, axis=0)
                    block.self_attn.q.bias = q_b
                    block.self_attn.k.bias = k_b
                    block.self_attn.v.bias = v_b
            else:
                for proj in ("q", "k", "v"):
                    if f"{sa_p}{proj}.weight" in weights:
                        setattr(getattr(block.self_attn, proj), "weight", _to_mlx(weights[f"{sa_p}{proj}.weight"]))
                    if f"{sa_p}{proj}.bias" in weights:
                        setattr(getattr(block.self_attn, proj), "bias", _to_mlx(weights[f"{sa_p}{proj}.bias"]))

            if f"{sa_p}norm_q.weight" in weights:
                block.self_attn.norm_q.weight = _to_mlx(weights[f"{sa_p}norm_q.weight"])
            if f"{sa_p}norm_k.weight" in weights:
                block.self_attn.norm_k.weight = _to_mlx(weights[f"{sa_p}norm_k.weight"])
            if f"{sa_p}o.weight" in weights:
                block.self_attn.o.weight = _to_mlx(weights[f"{sa_p}o.weight"])
            if f"{sa_p}o.bias" in weights:
                block.self_attn.o.bias = _to_mlx(weights[f"{sa_p}o.bias"])

            # Cross-attention
            ca_p = f"{p}cross_attn."
            for proj in ("q", "k", "v", "o"):
                if f"{ca_p}{proj}.weight" in weights:
                    setattr(getattr(block.cross_attn, proj), "weight", _to_mlx(weights[f"{ca_p}{proj}.weight"]))
                if f"{ca_p}{proj}.bias" in weights:
                    setattr(getattr(block.cross_attn, proj), "bias", _to_mlx(weights[f"{ca_p}{proj}.bias"]))
            if f"{ca_p}norm_q.weight" in weights:
                block.cross_attn.norm_q.weight = _to_mlx(weights[f"{ca_p}norm_q.weight"])
            if f"{ca_p}norm_k.weight" in weights:
                block.cross_attn.norm_k.weight = _to_mlx(weights[f"{ca_p}norm_k.weight"])

            # Norm3
            if f"{p}norm3.weight" in weights:
                block.norm3.weight = _to_mlx(weights[f"{p}norm3.weight"])
            if f"{p}norm3.bias" in weights:
                block.norm3.bias = _to_mlx(weights[f"{p}norm3.bias"])

            # FFN
            for ffn_k, attr in [("ffn.0", "ffn_0"), ("ffn.2", "ffn_2")]:
                if f"{p}{ffn_k}.weight" in weights:
                    setattr(getattr(block, attr), "weight", _to_mlx(weights[f"{p}{ffn_k}.weight"]))
                if f"{p}{ffn_k}.bias" in weights:
                    setattr(getattr(block, attr), "bias", _to_mlx(weights[f"{p}{ffn_k}.bias"]))

        # Output head
        if "head.modulation" in weights:
            self.head.modulation = _to_mlx(weights["head.modulation"])
        if "head.head.weight" in weights:
            self.head.head.weight = _to_mlx(weights["head.head.weight"])
        if "head.head.bias" in weights:
            self.head.head.bias = _to_mlx(weights["head.head.bias"])
