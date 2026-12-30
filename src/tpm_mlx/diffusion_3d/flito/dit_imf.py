#
# For licensing see accompanying LICENSE file.
# Copyright (C) 2026 Apple Inc. All Rights Reserved.
#
# MLX implementation of the multi-head full-self-attention diffusion transformer.
# Inference only — mirrors src/lito/models/dit_imf.py.

import typing as T

from mlx import nn
import mlx.core as mx

from tpm_mlx.diffusion_3d.flito.dit import ConditionEmbedder, pixart_modulate
from tpm_mlx.diffusion_3d.flito.layers import (
    FinalLayerWithRMSNorm,
    Mlp,
    RMSNorm,
    SelfAttentionLayer,
    SinusoidalEmbedder,
    SwiGLUFeedForward,
)

# Names of every conditioning input the model can consume, in the order they
# are concatenated into the input sequence. Mirrors lito.models.dit_imf.
_COND_NAMES = (
    "time_start",
    "time_end",
    "time_delta",
    "cfg_scale",
    "cfg_start_time",
    "cfg_end_time",
)


class FullSelfDiTBlock(nn.Module):
    """DiT block with self-attention only (cond tokens are concatenated upstream).

    Two paths:
      * ``use_adaln=True``: PixArt-style adaLN modulation from a 6-vector split of
        ``scale_shift_table + t``.
      * ``use_adaln=False``: pure prenorm, gated by per-channel ``attn_scale`` /
        ``mlp_scale`` (zero-init at training time).

    Args:
        dim_hidden: Hidden dimension.
        num_heads: Number of attention heads.
        mlp_ratio: MLP hidden dim ratio.
        use_rmsnorm: Whether SelfAttentionLayer applies RMSNorm to q/k.
        use_swiglu: Use SwiGLU MLP instead of standard MLP.
        use_adaln: Whether to use adaLN modulation from the timestep embedding.
        norm_type: ``"layernorm"`` or ``"rmsnorm"`` for ``norm1``/``norm2``.
            Must be ``"layernorm"`` when ``use_adaln=True`` (matches torch assertion).
    """

    def __init__(
        self,
        dim_hidden: int,
        num_heads: int,
        mlp_ratio: float = 4.0,
        use_rmsnorm: bool = True,
        use_swiglu: bool = False,
        use_adaln: bool = True,
        norm_type: str = "layernorm",
    ):
        super().__init__()
        if use_adaln:
            assert norm_type == "layernorm", f"adaln requires layernorm, got {norm_type}"

        self.dim_hidden = dim_hidden
        self.use_adaln = use_adaln

        self.attn = SelfAttentionLayer(
            dim_in=dim_hidden,
            dim_qkv=dim_hidden,
            num_heads=num_heads,
            use_rmsnorm=use_rmsnorm,
        )

        if norm_type == "layernorm":
            self.norm1 = nn.LayerNorm(dim_hidden, affine=False, eps=1e-6)
            self.norm2 = nn.LayerNorm(dim_hidden, affine=False, eps=1e-6)
        elif norm_type == "rmsnorm":
            self.norm1 = RMSNorm(dim_hidden, eps=1e-6)
            self.norm2 = RMSNorm(dim_hidden, eps=1e-6)
        else:
            raise NotImplementedError(norm_type)

        # Per-channel learnable scales (zero-init at training time, loaded from weights).
        self.attn_scale = mx.zeros((dim_hidden,))  # (d,)
        self.mlp_scale = mx.zeros((dim_hidden,))  # (d,)

        if use_swiglu:
            self.mlp = SwiGLUFeedForward(dim_hidden, int(dim_hidden * mlp_ratio))
        else:
            self.mlp = Mlp(
                in_features=dim_hidden,
                hidden_features=int(dim_hidden * mlp_ratio),
                out_features=dim_hidden,
            )

        if use_adaln:
            self.scale_shift_table = mx.zeros((6, dim_hidden))  # (6, d) — placeholder

    def __call__(self, x: mx.array, t: T.Optional[mx.array] = None) -> mx.array:
        """Forward pass.

        Args:
            x: Input sequence (latents + cond + time tokens). (b, seq_len, d)
            t: Adaln modulation input. (b, 6 * d) when ``use_adaln=True``, else None.

        Returns:
            Updated sequence. (b, seq_len, d)
        """
        b, n, c = x.shape

        if self.use_adaln:
            assert t is not None, "use_adaln=True requires t"
            mod = self.scale_shift_table[None] + t.reshape(b, 6, -1)  # (b, 6, d)
            shift_msa = mod[:, 0:1, :]  # (b, 1, d)
            scale_msa = mod[:, 1:2, :]
            gate_msa = mod[:, 2:3, :]
            shift_mlp = mod[:, 3:4, :]
            scale_mlp = mod[:, 4:5, :]
            gate_mlp = mod[:, 5:6, :]

            y = (gate_msa * self.attn_scale) * self.attn(pixart_modulate(self.norm1(x), shift_msa, scale_msa))
            x = x + y  # (b, n, d)
            x = x + (gate_mlp * self.mlp_scale) * self.mlp(pixart_modulate(self.norm2(x), shift_mlp, scale_mlp))
        else:
            y = self.attn_scale * self.attn(self.norm1(x))  # (b, n, d)
            x = x + y
            x = x + self.mlp_scale * self.mlp(self.norm2(x))

        return x  # (b, n, d)


class MultiHeadFullSelfDiffusionTransformer(nn.Module):
    """Full-self-attention DiT with concatenated conditioning tokens and multi-modality output.

    Latents, conditioning tokens, and (variable-count) time/CFG conditioning
    tokens are concatenated and processed jointly by self-attention. The first
    ``num_shared_blocks`` are shared; afterwards, ``num_modality_blocks``
    per-modality blocks produce ``num_modalities`` outputs.

    Args:
        num_latent: Total number of latent positions (before patchification).
        dim_latent: Latent feature dimension.
        dim_hidden: Transformer hidden dimension.
        dim_cond_token: Cross-conditioning token dimension. None disables conditioning.
        patch_size: Latent patch size.
        num_time_start_tokens / num_time_end_tokens / num_time_delta_tokens:
            Number of tokens to inject for each time-related quantity.
        num_cfg_scale_tokens / num_cfg_start_time_tokens / num_cfg_end_time_tokens:
            Number of tokens for CFG-related conditioning.
        use_adaln_*: Whether the corresponding embedding contributes to adaLN modulation.
        num_shared_blocks: Number of shared transformer blocks.
        num_modality_blocks: Number of modality-specific blocks per head.
        num_modalities: Number of output heads.
        num_self_heads: Attention heads per block.
        use_rmsnorm: Whether SelfAttentionLayer applies RMSNorm to q/k.
        use_swiglu: Use SwiGLU MLP.
        mlp_ratio: MLP hidden dim ratio.
        norm_type: ``"layernorm"`` or ``"rmsnorm"`` for block norms.
        dim_output: Output feature dimension. Defaults to ``dim_latent``.
    """

    def __init__(
        self,
        num_latent: int,
        dim_latent: int,
        dim_hidden: int,
        dim_cond_token: T.Optional[int] = None,
        patch_size: int = 1,
        num_time_start_tokens: int = 0,
        num_time_end_tokens: int = 0,
        num_time_delta_tokens: int = 0,
        num_cfg_scale_tokens: int = 0,
        num_cfg_start_time_tokens: int = 0,
        num_cfg_end_time_tokens: int = 0,
        use_adaln_time_start: bool = False,
        use_adaln_time_end: bool = False,
        use_adaln_time_delta: bool = False,
        use_adaln_cfg_scale: bool = False,
        use_adaln_cfg_start_time: bool = False,
        use_adaln_cfg_end_time: bool = False,
        num_shared_blocks: int = 28,
        num_modality_blocks: int = 0,
        num_modalities: int = 1,
        num_self_heads: int = 18,
        use_rmsnorm: bool = True,
        use_swiglu: bool = True,
        mlp_ratio: float = 4.0,
        norm_type: str = "rmsnorm",
        dim_output: T.Optional[int] = None,
    ):
        super().__init__()
        assert num_latent % patch_size == 0, f"num_latent {num_latent} must be divisible by patch_size {patch_size}"

        self.num_latent_patch = num_latent // patch_size
        self.dim_latent_in = dim_latent * patch_size
        self.patch_size = patch_size
        self.dim_hidden = dim_hidden
        self.dim_cond_token = dim_cond_token
        self.dim_output = dim_output if dim_output is not None else dim_latent
        self.num_modalities = num_modalities

        # Per-quantity flags (mirror torch).
        self._cond_specs: T.List[T.Tuple[str, bool, bool, int]] = [
            (
                "time_start",
                num_time_start_tokens > 0 or use_adaln_time_start,
                use_adaln_time_start,
                num_time_start_tokens,
            ),
            ("time_end", num_time_end_tokens > 0 or use_adaln_time_end, use_adaln_time_end, num_time_end_tokens),
            (
                "time_delta",
                num_time_delta_tokens > 0 or use_adaln_time_delta,
                use_adaln_time_delta,
                num_time_delta_tokens,
            ),
            ("cfg_scale", num_cfg_scale_tokens > 0 or use_adaln_cfg_scale, use_adaln_cfg_scale, num_cfg_scale_tokens),
            (
                "cfg_start_time",
                num_cfg_start_time_tokens > 0 or use_adaln_cfg_start_time,
                use_adaln_cfg_start_time,
                num_cfg_start_time_tokens,
            ),
            (
                "cfg_end_time",
                num_cfg_end_time_tokens > 0 or use_adaln_cfg_end_time,
                use_adaln_cfg_end_time,
                num_cfg_end_time_tokens,
            ),
        ]
        self.use_time_delta = num_time_delta_tokens > 0 or use_adaln_time_delta
        self.use_cfg_scale = num_cfg_scale_tokens > 0 or use_adaln_cfg_scale

        # Build embedders & adaln projections only for needed inputs.
        # adaln_mlp_dict stores raw nn.Linear (silu is applied in forward).
        # State-dict remap turns `adaln_mlp_dict.{name}.1.{w,b}` into `adaln_mlp_dict.{name}.{w,b}`.
        time_embedder_dict: T.Dict[str, SinusoidalEmbedder] = {}
        adaln_mlp_dict: T.Dict[str, nn.Linear] = {}
        total_input_cond_tokens = 0
        use_adaln = False
        for name, is_needed, use_adaln_n, num_tokens in self._cond_specs:
            if not is_needed:
                continue
            time_embedder_dict[name] = SinusoidalEmbedder(hidden_size=dim_hidden, frequency_embedding_size=256)
            if use_adaln_n:
                adaln_mlp_dict[name] = nn.Linear(dim_hidden, 6 * dim_hidden, bias=True)
                use_adaln = True
            total_input_cond_tokens += num_tokens

        self.time_embedder_dict = time_embedder_dict  # MLX traverses dicts of modules
        self.adaln_mlp_dict = adaln_mlp_dict
        self.total_input_cond_tokens = total_input_cond_tokens
        self.use_adaln = use_adaln

        # Positional embeddings — placeholders, loaded from weights.
        self.cond_pos_mtx = mx.zeros((max(total_input_cond_tokens, 1), dim_hidden))  # (nt, d)
        self.pos_mtx = mx.zeros((self.num_latent_patch, dim_hidden))  # (nl, d)

        # Latent token projection.
        self.z_proj = nn.Linear(self.dim_latent_in, dim_hidden)

        # Cross-conditioning token embedding.
        if dim_cond_token is not None:
            self.cond_embedder = ConditionEmbedder(dim_cond_token=dim_cond_token, dim_hidden=dim_hidden)

        # Shared transformer blocks.
        self.shared_blocks = [
            FullSelfDiTBlock(
                dim_hidden=dim_hidden,
                num_heads=num_self_heads,
                mlp_ratio=mlp_ratio,
                use_rmsnorm=use_rmsnorm,
                use_swiglu=use_swiglu,
                use_adaln=use_adaln,
                norm_type=norm_type,
            )
            for _ in range(num_shared_blocks)
        ]

        # Modality-specific blocks (list-of-list) + per-modality final layers.
        self.modality_blocks = [
            [
                FullSelfDiTBlock(
                    dim_hidden=dim_hidden,
                    num_heads=num_self_heads,
                    mlp_ratio=mlp_ratio,
                    use_rmsnorm=use_rmsnorm,
                    use_swiglu=use_swiglu,
                    use_adaln=use_adaln,
                    norm_type=norm_type,
                )
                for _ in range(num_modality_blocks)
            ]
            for _ in range(num_modalities)
        ]
        self.modality_final_layers = [
            FinalLayerWithRMSNorm(dim_input=dim_hidden, dim_output=self.dim_output * patch_size)
            for _ in range(num_modalities)
        ]

    def patchify(self, x: mx.array) -> mx.array:
        """(b, p*t, c) -> (b, t, p*c)."""
        b, n, c = x.shape
        p = self.patch_size
        return x.reshape(b, n // p, p * c)

    def unpatchify(self, x: mx.array) -> mx.array:
        """(b, t, p*c) -> (b, p*t, c)."""
        b, t, pc = x.shape
        p = self.patch_size
        return x.reshape(b, t * p, pc // p)

    def __call__(
        self,
        tokens: mx.array,
        t_start: mx.array,
        t_end: T.Optional[mx.array] = None,
        cfg_scale: T.Optional[mx.array] = None,
        cfg_start_time: T.Optional[mx.array] = None,
        cfg_end_time: T.Optional[mx.array] = None,
        cond: T.Optional[mx.array] = None,
        cond_drop_mask: T.Optional[mx.array] = None,
        modality_idxs: T.Optional[T.List[int]] = None,
    ) -> T.List[mx.array]:
        """Forward pass.

        Args:
            tokens: Latent tokens. (b, num_latent, dim_latent)
            t_start: Start time. (b,)
            t_end: End time. (b,)
            cfg_scale / cfg_start_time / cfg_end_time: Optional CFG inputs. (b,)
            cond: Conditioning tokens. (b, m, dim_cond_token)
            cond_drop_mask: Drop mask for CFG. (b,)
            modality_idxs: Which output heads to compute. None = all.

        Returns:
            List of (b, num_latent, dim_output) — one per requested modality.
        """
        b = tokens.shape[0]

        # CFG-scale remapping (matches torch: 1 - 1/clamp(cfg_scale, 1)).
        if cfg_scale is not None:
            cfg_scale = 1.0 - 1.0 / mx.maximum(cfg_scale, mx.array(1.0, dtype=cfg_scale.dtype))

        if modality_idxs is None:
            modality_idxs = list(range(self.num_modalities))

        t_delta = (t_end - t_start) if (t_end is not None and self.use_time_delta) else None

        # Build conditioning tokens & adaLN input.
        arr_by_name = {
            "time_start": t_start,
            "time_end": t_end,
            "time_delta": t_delta,
            "cfg_scale": cfg_scale,
            "cfg_start_time": cfg_start_time,
            "cfg_end_time": cfg_end_time,
        }
        all_time_cond_tokens: T.List[mx.array] = []
        adaln_input: T.Optional[mx.array] = None
        for name, is_needed, use_adaln_n, num_tokens in self._cond_specs:
            if not is_needed:
                continue
            arr = arr_by_name[name]
            assert arr is not None, f"missing input for {name}"
            arr = mx.broadcast_to(arr, (b,))  # (b,)

            time_cond = self.time_embedder_dict[name](arr)  # (b, d)

            if use_adaln_n:
                proj = self.adaln_mlp_dict[name](nn.silu(time_cond))  # (b, 6*d)
                adaln_input = proj if adaln_input is None else adaln_input + proj

            if num_tokens > 0:
                # Expand to (b, num_tokens, d).
                tok = mx.broadcast_to(mx.expand_dims(time_cond, axis=-2), (b, num_tokens, time_cond.shape[-1]))
                all_time_cond_tokens.append(tok)

        if all_time_cond_tokens:
            cond_time = (
                mx.concatenate(all_time_cond_tokens, axis=-2)
                if len(all_time_cond_tokens) > 1
                else all_time_cond_tokens[0]
            )
            cond_time = cond_time + self.cond_pos_mtx[None]  # (b, total_tokens, d)
        else:
            cond_time = None

        # Cond embedding.
        if cond is not None and self.dim_cond_token is not None:
            cond = self.cond_embedder(cond, force_drop_ids=cond_drop_mask)  # (b, m, d)

        # Latent path.
        latents = self.patchify(tokens)  # (b, nl, p*dl)
        latents = self.z_proj(latents)  # (b, nl, d)
        latents = latents + self.pos_mtx[None]  # (b, nl, d)

        # Concatenate [latent, cond, time_cond] for joint self-attention.
        seq: T.List[mx.array] = [latents]
        if cond is not None:
            seq.append(cond)
        if cond_time is not None:
            seq.append(cond_time)
        x = mx.concatenate(seq, axis=-2) if len(seq) > 1 else seq[0]

        # Shared blocks.
        for block in self.shared_blocks:
            x = block(x=x, t=adaln_input)

        # Modality blocks + final layer.
        outs: T.List[mx.array] = []
        for midx in modality_idxs:
            mod_x = x
            for block in self.modality_blocks[midx]:
                mod_x = block(x=mod_x, t=adaln_input)
            mod_out = self.modality_final_layers[midx](mod_x[:, : self.num_latent_patch])  # (b, nl, p*dout)
            mod_out = self.unpatchify(mod_out)  # (b, p*nl, dout)
            outs.append(mod_out)

        return outs

    def forward_with_cfg(
        self,
        tokens: mx.array,
        t_start: mx.array,
        t_end: T.Optional[mx.array] = None,
        cfg_scale: float = 1.0,
        cfg_start_time: T.Optional[mx.array] = None,
        cfg_end_time: T.Optional[mx.array] = None,
        cond: T.Optional[mx.array] = None,
        cond_drop_mask: T.Optional[mx.array] = None,
        modality_idxs: T.Optional[T.List[int]] = None,
    ) -> T.List[mx.array]:
        """Classifier-free guidance forward pass.

        Mirrors lito.models.dit_imf.forward_with_cfg. The caller passes batches
        already doubled along axis 0 (first half conditional, second half
        unconditional via cond_drop_mask). For each modality output, the
        conditional half and unconditional half are mixed with cfg_scale and
        the result is broadcast back to the doubled-batch shape.

        Only valid when the model was NOT trained with cfg_scale as an input
        (``use_cfg_scale=False``); otherwise CFG is already distilled in.

        Args:
            tokens: Already-doubled latent tokens. (2b, n, d)
            t_start / t_end: Doubled time vectors. (2b,)
            cfg_scale: Scalar guidance strength.
            cond / cond_drop_mask: Doubled conditioning + drop mask. (2b, m, dc), (2b,)
            modality_idxs: Which heads to compute.

        Returns:
            CFG-mixed outputs, doubled along batch. List per modality, each (2b, n, dout).
        """
        assert not self.use_cfg_scale, (
            "forward_with_cfg requires use_cfg_scale=False (CFG already distilled in otherwise)"
        )
        assert tokens.shape[0] % 2 == 0, f"batch must be even, got {tokens.shape[0]}"

        modality_outs = self(
            tokens=tokens,
            t_start=t_start,
            t_end=t_end,
            cfg_scale=None,  # not consumed since use_cfg_scale=False
            cfg_start_time=cfg_start_time,
            cfg_end_time=cfg_end_time,
            cond=cond,
            cond_drop_mask=cond_drop_mask,
            modality_idxs=modality_idxs,
        )  # list of (2b, n, dout)

        mixed: T.List[mx.array] = []
        for out in modality_outs:
            mid = out.shape[0] // 2
            cond_eps = out[:mid]  # (b, n, dout)
            uncond_eps = out[mid:]  # (b, n, dout)
            half_eps = uncond_eps + cfg_scale * (cond_eps - uncond_eps)  # (b, n, dout)
            mixed.append(mx.concatenate([half_eps, half_eps], axis=0))  # (2b, n, dout)

        return mixed
