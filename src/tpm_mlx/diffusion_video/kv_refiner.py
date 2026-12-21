# Copyright © 2026 TPM-MLX Authors. All rights reserved.
# Licensed under the MIT License.

"""FastFrames KV Refinement Network in native Apple Silicon MLX.

Refines the noisy Key/Value cache entries in-place after each frame's denoising pass,
ensuring causal temporal stability across extended video sequences without drift.
"""

from typing import Tuple, Sequence, Optional
import mlx.core as mx
import mlx.nn as nn


def sinusoidal_embedding_1d(dim: int, position: mx.array) -> mx.array:
    """1D Sinusoidal positional/timestep embedding."""
    half = dim // 2
    pos = position.astype(mx.float32)
    div = mx.arange(half, dtype=mx.float32) / float(half)
    omega = mx.power(10000.0, -div)
    sinusoid = pos[:, None] * omega[None, :]
    return mx.concatenate([mx.cos(sinusoid), mx.sin(sinusoid)], axis=-1)


class TimestepEmbedder(nn.Module):
    """Embeds scalar timesteps into dimension d_a."""

    def __init__(self, d_a: int = 768, freq_dim: int = 256):
        super().__init__()
        self.freq_dim = freq_dim
        self.mlp_0 = nn.Linear(freq_dim, d_a)
        self.mlp_2 = nn.Linear(d_a, d_a)

    def __call__(self, t: mx.array) -> mx.array:
        emb = sinusoidal_embedding_1d(self.freq_dim, mx.reshape(t, (-1,)))
        h = nn.silu(self.mlp_0(emb))
        return self.mlp_2(h)


class Modulation(nn.Module):
    """AdaLN modulation projecting conditioning embedding into n shift/scale/gate vectors."""

    def __init__(self, d_a: int = 768, n: int = 6):
        super().__init__()
        self.n = n
        self.lin = nn.Linear(d_a, n * d_a)

    def __call__(self, e: mx.array) -> Sequence[mx.array]:
        # e: [B, d_a] -> [B, 1, n, d_a]
        h = self.lin(nn.silu(e))
        B = h.shape[0]
        h = h.reshape(B, 1, self.n, -1)
        return [h[:, :, i, :] for i in range(self.n)]


class StemBlock(nn.Module):
    """Spatial pre-norm self-attention transformer block with AdaLN modulation."""

    def __init__(self, d_a: int = 768, n_heads: int = 8, mlp_mult: int = 4):
        super().__init__()
        self.n_heads = n_heads
        self.head_dim = d_a // n_heads
        self.norm1 = nn.LayerNorm(d_a, affine=False)
        self.qkv = nn.Linear(d_a, 3 * d_a)
        self.proj = nn.Linear(d_a, d_a)
        self.norm2 = nn.LayerNorm(d_a, affine=False)
        self.mlp_0 = nn.Linear(d_a, d_a * mlp_mult)
        self.mlp_2 = nn.Linear(d_a * mlp_mult, d_a)
        self.mod = Modulation(d_a, 6)

    def __call__(self, x: mx.array, e: mx.array) -> mx.array:
        # x: [B, S, d_a], e: [B, d_a]
        B, S, _ = x.shape
        sh1, sc1, g1, sh2, sc2, g2 = self.mod(e)
        
        # Norm 1 + AdaLN
        h = self.norm1(x) * (1.0 + sc1) + sh1
        
        # Self-Attention
        qkv = self.qkv(h)  # [B, S, 3 * d_a]
        q = qkv[:, :, :self.n_heads * self.head_dim]
        k = qkv[:, :, self.n_heads * self.head_dim:2 * self.n_heads * self.head_dim]
        v = qkv[:, :, 2 * self.n_heads * self.head_dim:]
        
        q = q.reshape(B, S, self.n_heads, self.head_dim).transpose(0, 2, 1, 3)
        k = k.reshape(B, S, self.n_heads, self.head_dim).transpose(0, 2, 1, 3)
        v = v.reshape(B, S, self.n_heads, self.head_dim).transpose(0, 2, 1, 3)
        
        scale_factor = 1.0 / (self.head_dim ** 0.5)
        attn = mx.fast.scaled_dot_product_attention(q, k, v, scale=scale_factor)  # [B, n_heads, S, head_dim]
        attn = attn.transpose(0, 2, 1, 3).reshape(B, S, -1)
        x = x + g1 * self.proj(attn)
        
        # Norm 2 + AdaLN + MLP
        h = self.norm2(x) * (1.0 + sc2) + sh2
        mlp_out = self.mlp_2(nn.gelu(self.mlp_0(h)))
        x = x + g2 * mlp_out
        return x


class GroupedKVRepairHeads(nn.Module):
    """Batched GEMM refinement heads for 30 DiT layers."""

    def __init__(self, num_blocks: int = 30, dim: int = 1536, d_a: int = 768, num_heads: int = 12, head_dim: int = 128, mlp_mult: int = 2):
        super().__init__()
        self.num_blocks = num_blocks
        self.dim = dim
        self.d_a = d_a
        self.num_heads = num_heads
        self.head_dim = head_dim
        
        # Grouped GEMM parameter tensors across all 30 layers
        self.proj_k_w = mx.zeros((num_blocks, dim, d_a))
        self.proj_k_b = mx.zeros((num_blocks, 1, d_a))
        self.proj_v_w = mx.zeros((num_blocks, dim, d_a))
        self.proj_v_b = mx.zeros((num_blocks, 1, d_a))
        self.fuse_w = mx.zeros((num_blocks, 3 * d_a, d_a))
        self.fuse_b = mx.zeros((num_blocks, 1, d_a))
        self.mod_w = mx.zeros((num_blocks, d_a, 2 * d_a))
        self.mod_b = mx.zeros((num_blocks, 1, 2 * d_a))
        self.m0_w = mx.zeros((num_blocks, d_a, d_a * mlp_mult))
        self.m0_b = mx.zeros((num_blocks, 1, d_a * mlp_mult))
        self.m2_w = mx.zeros((num_blocks, d_a * mlp_mult, d_a))
        self.m2_b = mx.zeros((num_blocks, 1, d_a))
        self.dK_w = mx.zeros((num_blocks, d_a, dim))
        self.dK_b = mx.zeros((num_blocks, 1, dim))
        self.dV_w = mx.zeros((num_blocks, d_a, dim))
        self.dV_b = mx.zeros((num_blocks, 1, dim))
        self.v_logscale = mx.zeros((num_blocks, 1, dim))
        
        # Stem projection
        self.phi_proj = nn.Linear(d_a, d_a, bias=False)

    def _renorm_per_head(self, x: mx.array, ref: mx.array) -> mx.array:
        """Preserves per-head norm of post-RoPE keys."""
        # x, ref: [30, S, dim]
        L, S, _ = x.shape
        xh = x.reshape(L, S, self.num_heads, self.head_dim)
        rh = ref.reshape(L, S, self.num_heads, self.head_dim)
        
        x_norm = mx.linalg.norm(xh, axis=-1, keepdims=True) + 1e-6
        ref_norm = mx.linalg.norm(rh, axis=-1, keepdims=True)
        xh_scaled = xh * (ref_norm / x_norm)
        return xh_scaled.reshape(L, S, -1)

    def __call__(self, nK: mx.array, nV: mx.array, phi: mx.array, e: mx.array) -> Tuple[mx.array, mx.array]:
        """Refines all 30 layers in parallel using batched matrix multiplications."""
        # nK, nV: [30, S, dim]
        # phi: [1, S, d_a], e: [1, d_a]
        phi_v = self.phi_proj(phi)  # [1, S, d_a]
        phi_v = mx.broadcast_to(phi_v, (self.num_blocks, phi.shape[1], self.d_a))
        
        # Project K and V
        pk = nK @ self.proj_k_w + self.proj_k_b  # [30, S, d_a]
        pv = nV @ self.proj_v_w + self.proj_v_b  # [30, S, d_a]
        
        # Fuse with stem context
        fused = mx.concatenate([pk, pv, phi_v], axis=-1)  # [30, S, 3*d_a]
        h = fused @ self.fuse_w + self.fuse_b  # [30, S, d_a]
        
        # AdaLN modulation
        e1 = nn.silu(e).reshape(1, 1, self.d_a)
        mod = e1 @ self.mod_w + self.mod_b  # [30, 1, 2*d_a]
        shift = mod[:, :, :self.d_a]
        scale = mod[:, :, self.d_a:]
        
        # LayerNorm over d_a
        h_mean = mx.mean(h, axis=-1, keepdims=True)
        h_var = mx.var(h, axis=-1, keepdims=True)
        h_norm = (h - h_mean) / mx.sqrt(h_var + 1e-6)
        h = h_norm * (1.0 + scale) + shift
        
        # MLP
        h = nn.gelu(h @ self.m0_w + self.m0_b)
        h = h @ self.m2_w + self.m2_b  # [30, S, d_a]
        
        # Delta K and Delta V
        dK = h @ self.dK_w + self.dK_b
        dV = h @ self.dV_w + self.dV_b
        
        # Refined outputs
        k_refined = self._renorm_per_head(nK + dK, ref=nK)
        v_refined = (nV + dV) * mx.exp(self.v_logscale)
        return k_refined, v_refined


class KVRefinementNetwork(nn.Module):
    """Full KV Refinement Network combining stem transformer and 30-layer repair heads."""

    def __init__(self, dim: int = 1536, num_heads: int = 12, head_dim: int = 128, num_blocks: int = 30, d_a: int = 768, n_stem: int = 4):
        super().__init__()
        self.dim = dim
        self.num_blocks = num_blocks
        self.d_a = d_a
        
        self.t_embed = TimestepEmbedder(d_a=d_a, freq_dim=256)
        self.stem_in = nn.Linear(dim, d_a)
        self.stem_blocks = [StemBlock(d_a=d_a) for _ in range(n_stem)]
        self.stem_norm = nn.LayerNorm(d_a)
        self.heads_grouped = GroupedKVRepairHeads(num_blocks=num_blocks, dim=dim, d_a=d_a, num_heads=num_heads, head_dim=head_dim)

    def __call__(self, nK: mx.array, nV: mx.array, x0_latent: mx.array, t_refine: float = 833.3333) -> Tuple[mx.array, mx.array]:
        """Refines KV cache for the current frame.
        
        Args:
            nK: Noisy keys across 30 layers [30, S, dim]
            nV: Noisy values across 30 layers [30, S, dim]
            x0_latent: Patch embedded clean latents [1, S, dim]
            t_refine: Scalar refine timestep (default 833.33)
        """
        t = mx.array([t_refine], dtype=mx.float32)
        e = self.t_embed(t)  # [1, d_a]
        
        # Stem transformer
        h = self.stem_in(x0_latent)  # [1, S, d_a]
        for block in self.stem_blocks:
            h = block(h, e)
        phi = self.stem_norm(h)  # [1, S, d_a]
        
        # Repair heads across 30 layers
        k_refined, v_refined = self.heads_grouped(nK, nV, phi, e)
        return k_refined, v_refined

    def load_weights(self, safetensors_path: str):
        """Loads and maps PyTorch safetensors into MLX parameters."""
        import safetensors.torch as st
        with st.safe_open(safetensors_path, framework="pt") as f:
            weights = {k: f.get_tensor(k) for k in f.keys()}
            
        def _to_mlx(t):
            return mx.array(t.float().numpy())
            
        # Timestep embedder
        if "t_embed.mlp.0.weight" in weights:
            self.t_embed.mlp_0.weight = _to_mlx(weights["t_embed.mlp.0.weight"])
            self.t_embed.mlp_0.bias = _to_mlx(weights["t_embed.mlp.0.bias"])
            self.t_embed.mlp_2.weight = _to_mlx(weights["t_embed.mlp.2.weight"])
            self.t_embed.mlp_2.bias = _to_mlx(weights["t_embed.mlp.2.bias"])
            
        # Stem in
        if "stem_in.weight" in weights:
            self.stem_in.weight = _to_mlx(weights["stem_in.weight"])
            self.stem_in.bias = _to_mlx(weights["stem_in.bias"])
            
        # Stem norm
        if "stem_norm.weight" in weights:
            self.stem_norm.weight = _to_mlx(weights["stem_norm.weight"])
            self.stem_norm.bias = _to_mlx(weights["stem_norm.bias"])
            
        # Stem blocks
        for i, block in enumerate(self.stem_blocks):
            p = f"stem_blocks.{i}"
            if f"{p}.qkv.weight" in weights:
                block.qkv.weight = _to_mlx(weights[f"{p}.qkv.weight"])
                block.qkv.bias = _to_mlx(weights[f"{p}.qkv.bias"])
                block.proj.weight = _to_mlx(weights[f"{p}.proj.weight"])
                block.proj.bias = _to_mlx(weights[f"{p}.proj.bias"])
                block.mlp_0.weight = _to_mlx(weights[f"{p}.mlp.0.weight"])
                block.mlp_0.bias = _to_mlx(weights[f"{p}.mlp.0.bias"])
                block.mlp_2.weight = _to_mlx(weights[f"{p}.mlp.2.weight"])
                block.mlp_2.bias = _to_mlx(weights[f"{p}.mlp.2.bias"])
                block.mod.lin.weight = _to_mlx(weights[f"{p}.mod.lin.weight"])
                block.mod.lin.bias = _to_mlx(weights[f"{p}.mod.lin.bias"])
                
        # Grouped repair heads
        hg = self.heads_grouped
        gemm_p = "heads_grouped.gemms.0"
        if f"{gemm_p}.proj_k_w" in weights:
            hg.proj_k_w = _to_mlx(weights[f"{gemm_p}.proj_k_w"])
            hg.proj_k_b = _to_mlx(weights[f"{gemm_p}.proj_k_b"])
            hg.proj_v_w = _to_mlx(weights[f"{gemm_p}.proj_v_w"])
            hg.proj_v_b = _to_mlx(weights[f"{gemm_p}.proj_v_b"])
            hg.fuse_w = _to_mlx(weights[f"{gemm_p}.fuse_w"])
            hg.fuse_b = _to_mlx(weights[f"{gemm_p}.fuse_b"])
            hg.mod_w = _to_mlx(weights[f"{gemm_p}.mod_w"])
            hg.mod_b = _to_mlx(weights[f"{gemm_p}.mod_b"])
            hg.m0_w = _to_mlx(weights[f"{gemm_p}.m0_w"])
            hg.m0_b = _to_mlx(weights[f"{gemm_p}.m0_b"])
            hg.m2_w = _to_mlx(weights[f"{gemm_p}.m2_w"])
            hg.m2_b = _to_mlx(weights[f"{gemm_p}.m2_b"])
            hg.dK_w = _to_mlx(weights[f"{gemm_p}.dK_w"])
            hg.dK_b = _to_mlx(weights[f"{gemm_p}.dK_b"])
            hg.dV_w = _to_mlx(weights[f"{gemm_p}.dV_w"])
            hg.dV_b = _to_mlx(weights[f"{gemm_p}.dV_b"])
            hg.v_logscale = _to_mlx(weights[f"{gemm_p}.v_logscale"])
            
        phi_k = "heads_grouped.phi_proj.768.weight"
        if phi_k in weights:
            hg.phi_proj.weight = _to_mlx(weights[phi_k])
