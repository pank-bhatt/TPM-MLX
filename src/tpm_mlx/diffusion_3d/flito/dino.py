#
# For licensing see accompanying LICENSE file.
# Copyright (C) 2026 Apple Inc. All Rights Reserved.
#
# MLX implementation of the DINOv2 ViT backbone (with optional register tokens).
# Inference only — mirrors facebookresearch/dinov2's DinoVisionTransformer for
# the inference paths exercised by lito.models.dino.Dinov2.
#
# What is reproduced:
#   * forward_features → dict with x_norm_clstoken, x_norm_regtokens,
#     x_norm_patchtokens, x_prenorm
#   * _get_intermediate_layers_not_chunked → list of per-block outputs
#
# What is NOT reproduced (intentional):
#   * masking / mask_token (training-only)
#   * chunked_blocks code path (we always run the not-chunked path; the trainer
#     currently asserts chunked_blocks=False so this is fine)
#   * runtime bicubic pos_embed interpolation — pos_embed is *prebaked* at
#     converter time for one specific (target_ph, target_pw). If the demo image
#     size changes, the MLX model must be rebuilt (the converter takes
#     target_ph/target_pw, and the trainer-side cache key includes them).

import typing as T

from mlx import nn
import mlx.core as mx

from tpm_mlx.diffusion_3d.flito.layers import LayerScale, MlpExactGelu, SelfAttentionLayer


class PatchEmbed(nn.Module):
    """14x14 stride-14 conv that turns an image into patch tokens.

    The torch source uses ``nn.Conv2d`` in NCHW. MLX's ``nn.Conv2d`` is NHWC,
    so the converter transposes the kernel from ``(out, in, kh, kw)`` to
    ``(out, kh, kw, in)`` and we permute the input here.

    Args:
        in_channels: Number of input image channels (3 for RGB).
        embed_dim: Patch embedding dimension.
        patch_size: Patch / kernel / stride size (14 for DINOv2).
    """

    def __init__(self, in_channels: int, embed_dim: int, patch_size: int):
        super().__init__()
        self.in_channels = in_channels
        self.embed_dim = embed_dim
        self.patch_size = patch_size
        self.proj = nn.Conv2d(
            in_channels=in_channels,
            out_channels=embed_dim,
            kernel_size=patch_size,
            stride=patch_size,
        )

    def __call__(self, x: mx.array) -> mx.array:
        """Run the patch convolution.

        Args:
            x: Input image, NCHW. (b, c, h, w)

        Returns:
            Patch tokens. (b, ph * pw, embed_dim)
        """
        b, _c, h, w = x.shape
        ph = h // self.patch_size
        pw = w // self.patch_size
        x = mx.transpose(x, axes=(0, 2, 3, 1))  # (b, h, w, c)  NHWC for MLX Conv2d
        x = self.proj(x)  # (b, ph, pw, embed_dim)
        x = x.reshape(b, ph * pw, self.embed_dim)  # (b, ph * pw, embed_dim)
        return x


class DinoBlock(nn.Module):
    """One DINOv2 ViT block.

    Pre-norm structure with LayerScale on each residual branch::

        x = x + ls1(attn(norm1(x)))
        x = x + ls2(mlp(norm2(x)))

    Notes:
      * Attention has no QK normalization (DINOv2 doesn't use it). We use
        ``SelfAttentionLayer`` with ``use_rmsnorm=False``.
      * MLP uses **exact** GELU (``approximate='none'`` in torch). The
        existing ``Mlp`` class uses tanh-GELU which would silently bias each
        block by ~1e-4 — fatal across 24 blocks.
      * LayerScale gammas are trained to a wide range; storing them in fp32
        (when activations are fp16) is recommended but currently we keep
        weight dtype = activation dtype for simplicity.

    Args:
        embed_dim: Token feature dimension.
        num_heads: Number of attention heads.
        mlp_ratio: Hidden dim multiplier for the MLP.
        eps: LayerNorm epsilon.
    """

    def __init__(
        self,
        embed_dim: int,
        num_heads: int,
        mlp_ratio: float = 4.0,
        eps: float = 1e-6,
    ):
        super().__init__()
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.mlp_ratio = mlp_ratio

        self.norm1 = nn.LayerNorm(embed_dim, eps=eps, affine=True)
        self.attn = SelfAttentionLayer(
            dim_in=embed_dim,
            dim_qkv=embed_dim,
            num_heads=num_heads,
            use_rmsnorm=False,  # DINOv2 has no QK norm
            add_bias=True,
        )
        self.ls1 = LayerScale(embed_dim)

        self.norm2 = nn.LayerNorm(embed_dim, eps=eps, affine=True)
        hidden_features = int(embed_dim * mlp_ratio)
        self.mlp = MlpExactGelu(
            in_features=embed_dim,
            hidden_features=hidden_features,
            out_features=embed_dim,
        )
        self.ls2 = LayerScale(embed_dim)

    def __call__(self, x: mx.array) -> mx.array:
        """Forward pass.

        Args:
            x: Input tokens. (b, n, embed_dim)

        Returns:
            Output tokens. (b, n, embed_dim)
        """
        x = x + self.ls1(self.attn(self.norm1(x)))  # (b, n, d)
        x = x + self.ls2(self.mlp(self.norm2(x)))  # (b, n, d)
        return x


class MLXDinoViT(nn.Module):
    """MLX DINOv2 ViT backbone with optional register tokens.

    Faithful to the inference paths of facebookresearch/dinov2's
    ``DinoVisionTransformer`` for the variants used by LITO
    (``dinov2_vitl14`` / ``dinov2_vitl14_reg``).

    Token order at every layer: ``[CLS, registers..., patches...]``.

    The positional embedding is **prebaked** at construction time for one
    specific patch grid ``(target_ph, target_pw)`` — i.e. for one image size.
    If the demo ever serves a different image size, you must rebuild the MLX
    model from the torch source so the prebake gets recomputed (the converter
    does this; the lazy MLX-cache in the trainer must include ``(ph, pw)`` in
    its key).

    Args:
        embed_dim: Token feature dimension (1024 for ViT-L).
        patch_size: Patch / Conv2d kernel-and-stride size (14).
        num_heads: Number of attention heads (16 for ViT-L).
        num_blocks: Number of transformer blocks (24 for ViT-L).
        num_register_tokens: Number of register tokens (4 for *_reg variants, 0 otherwise).
        target_ph: Patch grid height for the prebaked pos_embed (= image_h / patch_size).
        target_pw: Patch grid width for the prebaked pos_embed (= image_w / patch_size).
        mlp_ratio: MLP hidden dim multiplier (4.0 for DINOv2).
        eps: LayerNorm epsilon.
    """

    def __init__(
        self,
        embed_dim: int,
        patch_size: int,
        num_heads: int,
        num_blocks: int,
        num_register_tokens: int,
        target_ph: int,
        target_pw: int,
        mlp_ratio: float = 4.0,
        eps: float = 1e-6,
    ):
        super().__init__()
        self.embed_dim = embed_dim
        self.patch_size = patch_size
        self.num_heads = num_heads
        self.num_blocks = num_blocks
        self.num_register_tokens = num_register_tokens
        self.target_ph = target_ph
        self.target_pw = target_pw

        self.patch_embed = PatchEmbed(
            in_channels=3,
            embed_dim=embed_dim,
            patch_size=patch_size,
        )

        # Token / position parameters — placeholders; loaded by the converter.
        # cls_token shape matches torch's (1, 1, d).
        self.cls_token = mx.zeros((1, 1, embed_dim))  # (1, 1, d)
        if num_register_tokens > 0:
            # register_tokens shape matches torch's (1, num_reg, d).
            self.register_tokens = mx.zeros((1, num_register_tokens, embed_dim))  # (1, num_reg, d)
        # pos_embed covers [CLS, patches] only — registers get NO pos add (matches upstream).
        # Prebaked at converter time for (target_ph, target_pw). Shape (1, 1 + ph*pw, d).
        self.pos_embed = mx.zeros((1, 1 + target_ph * target_pw, embed_dim))  # (1, 1 + ph*pw, d)

        self.blocks = [
            DinoBlock(
                embed_dim=embed_dim,
                num_heads=num_heads,
                mlp_ratio=mlp_ratio,
                eps=eps,
            )
            for _ in range(num_blocks)
        ]

        self.norm = nn.LayerNorm(embed_dim, eps=eps, affine=True)

    def _prepare_tokens(self, x: mx.array) -> mx.array:
        """Patch-embed image, prepend CLS+registers, add pos embed.

        Args:
            x: Input image, NCHW. (b, c, h, w)

        Returns:
            Token sequence. (b, 1 + num_register_tokens + ph*pw, embed_dim)
        """
        b = x.shape[0]
        h, w = x.shape[2], x.shape[3]
        ph, pw = h // self.patch_size, w // self.patch_size
        assert (ph, pw) == (self.target_ph, self.target_pw), (
            f"input grid ({ph}x{pw}) does not match prebaked pos_embed "
            f"grid ({self.target_ph}x{self.target_pw}) — rebuild the MLX model"
        )

        patches = self.patch_embed(x)  # (b, ph*pw, d)

        # Broadcast CLS / register tokens across the batch.
        cls = mx.broadcast_to(self.cls_token, (b, 1, self.embed_dim))  # (b, 1, d)

        # Add positional embedding to [CLS, patches]. Register tokens are
        # appended *after* the pos add and receive zero positional contribution
        # (matches upstream interpolate_pos_encoding which only emits 1+N_p slots).
        cls_pe = self.pos_embed[:, :1]  # (1, 1, d)
        patch_pe = self.pos_embed[:, 1:]  # (1, ph*pw, d)
        cls = cls + cls_pe  # (b, 1, d)
        patches = patches + patch_pe  # (b, ph*pw, d)

        if self.num_register_tokens > 0:
            regs = mx.broadcast_to(
                self.register_tokens, (b, self.num_register_tokens, self.embed_dim)
            )  # (b, num_reg, d)
            tokens = mx.concatenate([cls, regs, patches], axis=1)  # (b, 1+num_reg+ph*pw, d)
        else:
            tokens = mx.concatenate([cls, patches], axis=1)  # (b, 1+ph*pw, d)

        return tokens

    def __call__(self, x: mx.array) -> T.Dict[str, mx.array]:
        """Run forward_features.

        Args:
            x: ImageNet-normalized image, NCHW. (b, 3, h, w)

        Returns:
            Dict mirroring upstream ``forward_features`` for the variants we use:
              * ``x_prenorm`` — tokens before final norm. (b, 1+num_reg+ph*pw, d)
              * ``x_norm_clstoken`` — post-norm CLS. (b, d)
              * ``x_norm_regtokens`` — post-norm registers. (b, num_reg, d) (empty if no regs)
              * ``x_norm_patchtokens`` — post-norm patches. (b, ph*pw, d)
        """
        tokens = self._prepare_tokens(x)  # (b, 1+num_reg+ph*pw, d)
        for block in self.blocks:
            tokens = block(tokens)
        x_prenorm = tokens  # (b, 1+num_reg+ph*pw, d)
        x_norm = self.norm(x_prenorm)  # (b, 1+num_reg+ph*pw, d)

        n_extra = 1 + self.num_register_tokens
        out = {
            "x_prenorm": x_prenorm,  # (b, 1+num_reg+ph*pw, d)
            "x_norm_clstoken": x_norm[:, 0, :],  # (b, d) — torch returns 2D, not 3D
            "x_norm_patchtokens": x_norm[:, n_extra:, :],  # (b, ph*pw, d)
        }
        if self.num_register_tokens > 0:
            out["x_norm_regtokens"] = x_norm[:, 1:n_extra, :]  # (b, num_reg, d)
        else:
            out["x_norm_regtokens"] = x_norm[:, 1:1, :]  # (b, 0, d) — empty placeholder
        return out

    def get_intermediate_layers(
        self,
        x: mx.array,
        layer_idxs: T.Sequence[int],
    ) -> T.List[mx.array]:
        """Return the (pre-final-norm) outputs of selected blocks.

        Mirrors ``DinoVisionTransformer._get_intermediate_layers_not_chunked``.

        Args:
            x: ImageNet-normalized image, NCHW. (b, 3, h, w)
            layer_idxs: Block indices to capture. Negative indices are normalised
                to non-negative (e.g. -1 → num_blocks - 1).

        Returns:
            List of tensors, one per requested layer, in the order of
            ``layer_idxs``. Each tensor has shape (b, 1+num_reg+ph*pw, d).
        """
        idx_set = {i % self.num_blocks for i in layer_idxs}
        captured: T.Dict[int, mx.array] = {}

        tokens = self._prepare_tokens(x)
        for i, block in enumerate(self.blocks):
            tokens = block(tokens)
            if i in idx_set:
                captured[i] = tokens

        return [captured[i % self.num_blocks] for i in layer_idxs]
