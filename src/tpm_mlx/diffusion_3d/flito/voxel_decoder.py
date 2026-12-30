# Copyright (C) 2026 Apple Inc. All Rights Reserved.
# Adapted for TPM-MLX native Apple Silicon inference (no PyTorch3D / spconv).

"""LiTo voxel occupancy decoder (SSLatentDecoder + SparseStructureDecoder) and localized voxelization helpers."""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Sequence, Tuple

import mlx.core as mx
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class _FourierEmbed(nn.Module):
    def __init__(
        self,
        dim_pos: int,
        include_input: bool = True,
        min_freq_log2: float = 0.0,
        max_freq_log2: float = 5.0,
        num_freqs: int = 128,
        log_sampling: bool = True,
    ):
        super().__init__()
        self.dim_pos = dim_pos
        self.include_input = include_input
        self.num_freqs = num_freqs
        if log_sampling:
            freqs = 2.0 ** torch.linspace(min_freq_log2, max_freq_log2, num_freqs)
        else:
            freqs = torch.linspace(2.0 ** min_freq_log2, 2.0 ** max_freq_log2, num_freqs)
        self.register_buffer("freq_bands", freqs, persistent=True)
        self.dim_out = (dim_pos if include_input else 0) + dim_pos * num_freqs * 2

    def forward(self, pos: torch.Tensor) -> torch.Tensor:
        out: List[torch.Tensor] = []
        if self.include_input:
            out.append(pos)
        pe = pos.unsqueeze(-1) * self.freq_bands  # (*, dim_pos, num_freqs)
        batch_shape = pe.shape[:-2]
        flat = self.dim_pos * self.num_freqs
        out.append(torch.sin(pe).reshape(*batch_shape, flat))
        out.append(torch.cos(pe).reshape(*batch_shape, flat))
        return torch.cat(out, dim=-1)


class _RMSNorm(nn.Module):
    def __init__(self, d: int, eps: float = 1e-8):
        super().__init__()
        self.eps = eps
        self.scale = nn.Parameter(torch.ones(d))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xf = x.float()
        normed = xf * torch.rsqrt((xf * xf).mean(dim=-1, keepdim=True) + self.eps)
        return (normed * self.scale.float()).to(x.dtype)


class _Mlp(nn.Module):
    def __init__(self, in_features: int, hidden_features: int, out_features: Optional[int] = None, bias: bool = True):
        super().__init__()
        out_features = out_features or in_features
        self.fc1 = nn.Linear(in_features, hidden_features, bias=bias)
        self.fc2 = nn.Linear(hidden_features, out_features, bias=bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc2(F.gelu(self.fc1(x), approximate="tanh"))


class _SelfAttn(nn.Module):
    def __init__(self, dim_in: int, dim_qkv: int, num_heads: int, use_rmsnorm: bool = True, add_bias: bool = True):
        super().__init__()
        self.num_heads = num_heads
        self.dim_qkv = dim_qkv
        self.dim_head = dim_qkv // num_heads
        self.use_rmsnorm = use_rmsnorm
        self.linear_qkv = nn.Linear(dim_in, 3 * dim_qkv, bias=add_bias)
        self.linear_out = nn.Linear(dim_qkv, dim_in, bias=add_bias)
        if use_rmsnorm:
            self.rmsnorm_q = _RMSNorm(dim_qkv)
            self.rmsnorm_k = _RMSNorm(dim_qkv)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, n, _ = x.shape
        q, k, v = self.linear_qkv(x).chunk(3, dim=-1)
        if self.use_rmsnorm:
            q = self.rmsnorm_q(q)
            k = self.rmsnorm_k(k)
        q = q.view(b, n, self.num_heads, self.dim_head).transpose(1, 2)
        k = k.view(b, n, self.num_heads, self.dim_head).transpose(1, 2)
        v = v.view(b, n, self.num_heads, self.dim_head).transpose(1, 2)
        out = F.scaled_dot_product_attention(q, k, v)
        out = out.transpose(1, 2).reshape(b, n, self.dim_qkv)
        return self.linear_out(out)


class _CrossAttn(nn.Module):
    def __init__(self, dim_q: int, dim_kv: int, dim_qkv: int, num_heads: int, use_rmsnorm: bool = True, add_bias: bool = True):
        super().__init__()
        self.num_heads = num_heads
        self.dim_qkv = dim_qkv
        self.dim_head = dim_qkv // num_heads
        self.use_rmsnorm = use_rmsnorm
        self.layernorm_q = nn.LayerNorm(dim_q, eps=1e-6)
        self.layernorm_kv = nn.LayerNorm(dim_kv, eps=1e-6)
        self.linear_q = nn.Linear(dim_q, dim_qkv, bias=add_bias)
        self.linear_kv = nn.Linear(dim_kv, 2 * dim_qkv, bias=add_bias)
        self.linear_out = nn.Linear(dim_qkv, dim_q, bias=add_bias)
        if use_rmsnorm:
            self.rmsnorm_q = _RMSNorm(dim_qkv)
            self.rmsnorm_k = _RMSNorm(dim_qkv)

    def forward(self, query: torch.Tensor, kv: torch.Tensor) -> torch.Tensor:
        b, n, _ = query.shape
        m = kv.shape[1]
        q = self.linear_q(self.layernorm_q(query))
        k, v = self.linear_kv(self.layernorm_kv(kv)).chunk(2, dim=-1)
        if self.use_rmsnorm:
            q = self.rmsnorm_q(q)
            k = self.rmsnorm_k(k)
        q = q.view(b, n, self.num_heads, self.dim_head).transpose(1, 2)
        k = k.view(b, m, self.num_heads, self.dim_head).transpose(1, 2)
        v = v.view(b, m, self.num_heads, self.dim_head).transpose(1, 2)
        out = F.scaled_dot_product_attention(q, k, v)
        out = out.transpose(1, 2).reshape(b, n, self.dim_qkv)
        return self.linear_out(out)


class _PerceiverBlock(nn.Module):
    def __init__(
        self,
        dim_latent: int = 512,
        dim_token: int = 512,
        dim_qkv: int = 1024,
        num_self_attn: int = 2,
        num_self_heads: int = 8,
        num_cross_heads: int = 8,
        mlp_ratio: float = 4.0,
    ):
        super().__init__()
        self.ca_ln = nn.LayerNorm(dim_latent, eps=1e-6)
        self.ca_layer = _CrossAttn(dim_latent, dim_token, dim_qkv, num_cross_heads, use_rmsnorm=True, add_bias=True)
        self.ca_mlp = _Mlp(dim_latent, int(dim_latent * mlp_ratio), dim_latent, bias=True)
        self.ln1_layers = nn.ModuleList([nn.LayerNorm(dim_latent, eps=1e-6) for _ in range(num_self_attn)])
        self.ln2_layers = nn.ModuleList([nn.LayerNorm(dim_latent, eps=1e-6) for _ in range(num_self_attn)])
        self.sa_layers = nn.ModuleList([_SelfAttn(dim_latent, dim_qkv, num_self_heads, use_rmsnorm=True, add_bias=True) for _ in range(num_self_attn)])
        self.mlp_layers = nn.ModuleList([_Mlp(dim_latent, int(dim_latent * mlp_ratio), dim_latent, bias=True) for _ in range(num_self_attn)])

    def forward(self, latents: torch.Tensor, tokens: torch.Tensor) -> torch.Tensor:
        latents = latents + self.ca_layer(latents, tokens)
        latents = latents + self.ca_mlp(self.ca_ln(latents))
        for ln1, sa, ln2, mlp in zip(self.ln1_layers, self.sa_layers, self.ln2_layers, self.mlp_layers):
            latents = latents + sa(ln1(latents))
            latents = latents + mlp(ln2(latents))
        return latents


class _PerceiverEncoder(nn.Module):
    def __init__(self, num_blocks: int = 4, **block_kwargs):
        super().__init__()
        self.blocks = nn.ModuleList([_PerceiverBlock(**block_kwargs) for _ in range(num_blocks)])

    def forward(self, latents: torch.Tensor, tokens: torch.Tensor) -> torch.Tensor:
        for blk in self.blocks:
            latents = blk(latents, tokens)
        return latents


class _VectorDecoder(nn.Module):
    def __init__(
        self,
        dim_input_token: int = 512,
        res_ss_latent: int = 16,
        dim_perceiver: int = 512,
        num_blocks: int = 4,
        dim_qkv: int = 1024,
        num_self_attn: int = 2,
        num_self_heads: int = 8,
        num_cross_heads: int = 8,
        mlp_ratio: float = 4.0,
    ):
        super().__init__()
        self.init_shape = (res_ss_latent, res_ss_latent, res_ss_latent)
        self.zyx_pos_encoder = _FourierEmbed(
            dim_pos=3,
            include_input=True,
            min_freq_log2=0.0,
            max_freq_log2=math.log2(res_ss_latent) + 1.0,
            num_freqs=dim_perceiver // 4,
            log_sampling=True,
        )
        self.init_query_linear = nn.Linear(self.zyx_pos_encoder.dim_out, dim_perceiver)
        self.init_query = nn.Parameter(torch.randn(*self.init_shape, dim_perceiver))
        self.encoder = _PerceiverEncoder(
            num_blocks=num_blocks,
            dim_latent=dim_perceiver,
            dim_token=dim_input_token,
            dim_qkv=dim_qkv,
            num_self_attn=num_self_attn,
            num_self_heads=num_self_heads,
            num_cross_heads=num_cross_heads,
            mlp_ratio=mlp_ratio,
        )

    def forward(self, input_tokens: torch.Tensor) -> torch.Tensor:
        b = input_tokens.shape[0]
        q, h, w = self.init_shape
        z_lin = torch.linspace(-1.0, 1.0, q, device=input_tokens.device, dtype=torch.float32)
        y_lin = torch.linspace(-1.0, 1.0, h, device=input_tokens.device, dtype=torch.float32)
        x_lin = torch.linspace(-1.0, 1.0, w, device=input_tokens.device, dtype=torch.float32)
        zz, yy, xx = torch.meshgrid(z_lin, y_lin, x_lin, indexing="ij")
        coords = torch.stack([zz, yy, xx], dim=-1)  # (q, h, w, 3)
        pos_emb = self.init_query_linear(self.zyx_pos_encoder(coords).to(self.init_query.dtype))
        latents = (self.init_query + pos_emb).reshape(1, q * h * w, -1).expand(b, -1, -1)
        out = self.encoder(latents, input_tokens)
        return out.reshape(b, q, h, w, -1)


class _FinalLayer(nn.Module):
    def __init__(self, dim_input: int, dim_output: int):
        super().__init__()
        self.norm_final = nn.LayerNorm(dim_input, elementwise_affine=True, eps=1e-6)
        self.linear = nn.Linear(dim_input, dim_output)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.linear(self.norm_final(x))


class SSLatentDecoder(nn.Module):
    """Exact inference-only mirror of LiTo's `SSLatentDecoder` (194 tensors)."""

    def __init__(
        self,
        dim_latent: int = 32,
        res_ss_latent: int = 16,
        dim_ss_latent: int = 8,
        num_blocks: int = 4,
        dim_perceiver: int = 512,
        dim_qkv: int = 1024,
        num_self_attn: int = 2,
        num_self_heads: int = 8,
        num_cross_heads: int = 8,
        mlp_ratio: float = 4.0,
        dim_input_linear: int = 512,
    ):
        super().__init__()
        self.res_ss_latent = res_ss_latent
        self.dim_ss_latent = dim_ss_latent
        self.input_linear = nn.Linear(dim_latent, dim_input_linear)
        self.net = _VectorDecoder(
            dim_input_token=dim_input_linear,
            res_ss_latent=res_ss_latent,
            dim_perceiver=dim_perceiver,
            num_blocks=num_blocks,
            dim_qkv=dim_qkv,
            num_self_attn=num_self_attn,
            num_self_heads=num_self_heads,
            num_cross_heads=num_cross_heads,
            mlp_ratio=mlp_ratio,
        )
        self.final_layer = _FinalLayer(dim_input_linear, dim_ss_latent)

    def forward(self, latent_tokens: torch.Tensor) -> torch.Tensor:
        tokens = self.input_linear(latent_tokens)
        out = self.net(tokens)
        out = self.final_layer(out)
        return out.permute(0, 4, 1, 2, 3)  # (b, 8, 16, 16, 16)


# ---------------------------------------------------------------------------
# TRELLIS SparseStructureDecoder (ss_dec_conv3d_16l8_fp16, 74 tensors)
# ---------------------------------------------------------------------------

def _pixel_shuffle_3d(x: torch.Tensor, scale: int = 2) -> torch.Tensor:
    b, c, d, h, w = x.shape
    c_out = c // (scale ** 3)
    x = x.view(b, c_out, scale, scale, scale, d, h, w)
    x = x.permute(0, 1, 5, 2, 6, 3, 7, 4).contiguous()
    return x.view(b, c_out, d * scale, h * scale, w * scale)


class _ChannelLayerNorm3d(nn.LayerNorm):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_p = x.permute(0, 2, 3, 4, 1)
        out = super().forward(x_p)
        return out.permute(0, 4, 1, 2, 3)


class _ResBlock3d(nn.Module):
    def __init__(self, channels: int):
        super().__init__()
        self.norm1 = _ChannelLayerNorm3d(channels, elementwise_affine=True, eps=1e-6)
        self.conv1 = nn.Conv3d(channels, channels, kernel_size=3, padding=1)
        self.norm2 = _ChannelLayerNorm3d(channels, elementwise_affine=True, eps=1e-6)
        self.conv2 = nn.Conv3d(channels, channels, kernel_size=3, padding=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.conv1(F.silu(self.norm1(x)))
        h = self.conv2(F.silu(self.norm2(h)))
        return x + h


class _UpsampleBlock3d(nn.Module):
    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        self.conv = nn.Conv3d(in_channels, out_channels * 8, kernel_size=3, padding=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return _pixel_shuffle_3d(self.conv(x), 2)


class SparseStructureDecoder(nn.Module):
    """Exact mirror of TRELLIS `ss_dec_conv3d_16l8_fp16` (16^3 x 8 -> 64^3 x 1 logits)."""

    def __init__(
        self,
        latent_channels: int = 8,
        out_channels: int = 1,
        channels: Sequence[int] = (512, 128, 32),
        num_res_blocks: int = 2,
        num_res_blocks_middle: int = 2,
    ):
        super().__init__()
        self.input_layer = nn.Conv3d(latent_channels, channels[0], kernel_size=3, padding=1)
        self.middle_block = nn.Sequential(*[_ResBlock3d(channels[0]) for _ in range(num_res_blocks_middle)])

        blocks: List[nn.Module] = []
        for i, ch in enumerate(channels):
            for _ in range(num_res_blocks):
                blocks.append(_ResBlock3d(ch))
            if i < len(channels) - 1:
                blocks.append(_UpsampleBlock3d(ch, channels[i + 1]))
        self.blocks = nn.ModuleList(blocks)

        self.out_layer = nn.Sequential(
            _ChannelLayerNorm3d(channels[-1], elementwise_affine=True, eps=1e-6),
            nn.SiLU(),
            nn.Conv3d(channels[-1], out_channels, kernel_size=3, padding=1),
        )

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        h = self.input_layer(z)
        h = self.middle_block(h)
        for blk in self.blocks:
            h = blk(h)
        return self.out_layer(h)  # (b, 1, 64, 64, 64)


# ---------------------------------------------------------------------------
# Pure-NumPy / MLX Voxelization Helper for Localized-Voxel Self-Attention
# ---------------------------------------------------------------------------

def build_voxel_infos_for_mlx(
    coords_np: np.ndarray,
    cell_width: float = 0.25,
    num_blocks: int = 6,
    num_self_attn: int = 2,
    chunk_size: int = 30000,
) -> List[List[Dict[str, Any]]]:
    """Builds localized-voxel attention index maps for `MLXGaussianDecoderXv`.

    Replicates `plibs.ppoint.PackedPoint.get_bijk_info(attn_backend='pytorch')`
    for single-object inference (`b=1`) without PyTorch3D.
    """
    pts = np.asarray(coords_np, dtype=np.float32)
    n = pts.shape[0]
    cache: Dict[Tuple[float, float], Dict[str, Any]] = {}
    per_block: List[List[Dict[str, Any]]] = []

    for _ in range(num_blocks):
        blk_infos: List[Dict[str, Any]] = []
        for sa_idx in range(num_self_attn):
            shift = 0.5 * (sa_idx % 2) * cell_width
            key = (cell_width, shift)
            if key not in cache:
                ijk = np.floor((pts + shift) / cell_width).astype(np.int64)
                # Flip to (k, j, i) so x (i) moves fastest, matching ppoint.py
                kji = ijk[:, ::-1]
                # Pack into single sortable int64 key
                lo = kji.min(axis=0)
                rel = kji - lo
                span = rel.max(axis=0) + 1
                flat = (rel[:, 0] * int(span[1]) + rel[:, 1]) * int(span[2]) + rel[:, 2]
                _, inverse, counts = np.unique(flat, return_inverse=True, return_counts=True)
                forward_idxs = np.argsort(inverse, kind="stable").astype(np.int32)
                backward_idxs = np.empty_like(forward_idxs)
                backward_idxs[forward_idxs] = np.arange(n, dtype=np.int32)

                counts_i32 = counts.astype(np.int32)
                total_cells = counts_i32.shape[0]
                num_chunks = max(1, (total_cells + chunk_size - 1) // chunk_size)
                cu_seq_lens: List[mx.array] = []
                max_seq_lens: List[int] = []
                chunk_start_idxs: List[int] = []
                cur = 0
                for c_idx in range(num_chunks):
                    seg = counts_i32[c_idx * chunk_size : (c_idx + 1) * chunk_size]
                    cu = np.concatenate([np.zeros(1, dtype=np.int32), np.cumsum(seg, dtype=np.int32)])
                    cu_seq_lens.append(mx.array(cu))
                    max_seq_lens.append(int(seg.max()) if seg.size else 0)
                    chunk_start_idxs.append(cur)
                    cur += int(cu[-1])
                chunk_start_idxs.append(n)

                cache[key] = {
                    "forward_idxs": mx.array(forward_idxs),
                    "backward_idxs": mx.array(backward_idxs),
                    "cu_seq_lens": cu_seq_lens,
                    "max_seq_lens": max_seq_lens,
                    "chunk_start_idxs": chunk_start_idxs,
                }
            blk_infos.append(cache[key])
        per_block.append(blk_infos)
    return per_block


def occ_grid_to_coords(prob_zyx: np.ndarray, threshold: float = 0.5, grid_size: int = 64) -> Tuple[np.ndarray, np.ndarray]:
    """Converts a (64, 64, 64) [z, y, x] occupancy probability grid to:
      - `occ_ijk`: (N, 3) int32 voxel indices (i, j, k) along (x, y, z)
      - `init_coord`: (N, 3) float32 voxel centers in [-1, 1]
    """
    occ_xyz = np.transpose(prob_zyx >= threshold, (2, 1, 0))  # (x, y, z)
    ijk = np.argwhere(occ_xyz).astype(np.int32)  # (N, 3)
    cw = 2.0 / float(grid_size)
    centers = (ijk.astype(np.float32) + 0.5) * cw - 1.0
    return ijk, centers
