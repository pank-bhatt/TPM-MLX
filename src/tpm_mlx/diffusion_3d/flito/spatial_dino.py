#
# For licensing see accompanying LICENSE file.
# Copyright (C) 2026 Apple Inc. All Rights Reserved.
#
# MLX inference port of lito.models.dino.SpatialDinov2 (and its inner Dinov2 wrapper).
#
# What is reproduced:
#   * Dinov2.forward — ImageNet normalize, intermediate-layer extraction, optional
#     final-norm pass over each captured layer, cls / register / patch slicing.
#   * SpatialDinov2.forward — multi-layer concat-along-feature, optional non-affine
#     concat layernorm, learnable Conv2d branch (rgb / alpha / xyz_w / plucker /
#     hit), optional layernorm on the Conv2d output, optional patch-center ray
#     embedding (pinhole ray origin and/or plucker), learnable_paddings prepended
#     to the combined additional features, dino+additional concat along feature
#     dim, optional joint LayerNorm at the very end.
#
# What is NOT reproduced (intentional):
#   * resize_input — caller must resize to (target_ph * patch_size, target_pw * patch_size)
#     before calling. The prebaked pos_embed inside MLXDinoViT is bound to one grid.
#     IMPORTANT for the ray branch: torch's resize_input also RESCALES the intrinsic
#     to the resized resolution, so an MLX caller must pass the already-rescaled
#     intrinsic (i.e. ``resize_input(...)["intrinsic"]``), not the original one.
#   * use_grad_checkpointing / training-time random size buckets — inference only.
#   * xyz_w / hit input types — not used by any of the four production patch_encoder
#     configs. Adding them is straightforward but currently rejected with
#     NotImplementedError so we don't ship dead code. The per-PIXEL `plucker` input
#     type IS supported (it is reachable via cond_use_pixel_plucker), but the caller
#     must build and resize it in torch, since resize_input lives there — it is
#     distinct from the per-PATCH-CENTER plucker of append_patch_center_plucker.

import typing as T

from mlx import nn
import mlx.core as mx

from tpm_mlx.diffusion_3d.flito.dino import MLXDinoViT

_IMAGENET_MEAN = (0.485, 0.456, 0.406)
_IMAGENET_STD = (0.229, 0.224, 0.225)


def _imagenet_normalize_nchw(x: mx.array) -> mx.array:
    """Apply ImageNet mean/std normalization to an NCHW image.

    Args:
        x: Input image. (b, 3, h, w) [0, 1]

    Returns:
        Normalized image. (b, 3, h, w)
    """
    mean = mx.array(_IMAGENET_MEAN).reshape(1, 3, 1, 1)  # (1, 3, 1, 1)
    std = mx.array(_IMAGENET_STD).reshape(1, 3, 1, 1)  # (1, 3, 1, 1)
    return (x - mean) / std


def _layer_norm_nonaffine(x: mx.array, eps: float = 1e-5) -> mx.array:
    """Non-affine LayerNorm over the last axis.

    Equivalent to ``torch.nn.functional.layer_norm(x, x.shape[-1:])``.

    Args:
        x: Input tensor. (*, d)
        eps: Numerical epsilon.

    Returns:
        Normalized tensor. (*, d)
    """
    mean = mx.mean(x, axis=-1, keepdims=True)
    var = mx.mean((x - mean) ** 2, axis=-1, keepdims=True)
    return (x - mean) * mx.rsqrt(var + eps)


def _inv_intrinsic(intrinsic: mx.array) -> mx.array:
    """Analytic inverse of an upper-triangular intrinsic ``[fx s cx; 0 fy cy; 0 0 b]``.

    Mirrors ``plibs.rigid_motion.inv_intrinsic_tensors``, which is what the torch
    path uses (``generate_camera_rays_from_uv(use_quick_inv_intrinsic=True)``).
    Built from the closed form rather than ``mx.linalg.inv`` for two reasons: it
    matches the torch arithmetic op-for-op, and ``mx.linalg.inv`` is CPU-stream
    only in MLX, which would force a device round-trip mid-forward.

    Args:
        intrinsic:
            (*, 3, 3), Camera intrinsics.

    Returns:
        (*, 3, 3), Inverse intrinsics.
    """
    fx = intrinsic[..., 0, 0]  # (*,)
    s = intrinsic[..., 0, 1]  # (*,)
    cx = intrinsic[..., 0, 2]  # (*,)
    fy = intrinsic[..., 1, 1]  # (*,)
    cy = intrinsic[..., 1, 2]  # (*,)
    b = intrinsic[..., 2, 2]  # (*,)

    zero = mx.zeros_like(fx)  # (*,)
    row0 = mx.stack([1 / fx, -s / (fx * fy), -(cx * fy - cy * s) / (b * fx * fy)], axis=-1)  # (*, 3)
    row1 = mx.stack([zero, 1 / fy, -cy / (b * fy)], axis=-1)  # (*, 3)
    row2 = mx.stack([zero, zero, 1 / b], axis=-1)  # (*, 3)
    return mx.stack([row0, row1, row2], axis=-2)  # (*, 3, 3)


def _generate_camera_rays_from_uv(
    H_c2w: mx.array,  # (b, 4, 4)
    intrinsic: mx.array,  # (b, 3, 3)
    uv: mx.array,  # (b, hp, wp, 2uv)
) -> T.Tuple[mx.array, mx.array]:
    """Unproject image-plane uv to world-space rays.

    Mirrors ``plibs.utils.generate_camera_rays_from_uv`` with
    ``use_quick_inv_intrinsic=True, normalize_ray_direction=True``. uv is origin
    at top left, u to the right, v down, in continuous pixel coordinates where
    pixel ``p`` spans ``[p, p+1)`` (so its center is ``p + 0.5``).

    Args:
        H_c2w:
            (b, 4, 4), Camera-to-world homogeneous matrices.
        intrinsic:
            (b, 3, 3), Camera intrinsics at the resolution uv is expressed in.
        uv:
            (b, hp, wp, 2uv), Image-plane coordinates to unproject.

    Returns:
        ray_origin_w: (b, hp, wp, 3xyz), the camera center, broadcast per patch.
        ray_direction_w: (b, hp, wp, 3xyz), unit norm.
    """
    b, hp, wp, _2 = uv.shape
    assert _2 == 2, uv.shape

    uv1 = mx.concatenate([uv, mx.ones((b, hp, wp, 1), dtype=uv.dtype)], axis=-1)  # (b, hp, wp, 3)

    inv_intrinsic = _inv_intrinsic(intrinsic).reshape(b, 1, 1, 3, 3)  # (b, 1, 1, 3, 3)
    ray_direction_c = mx.squeeze(
        mx.matmul(inv_intrinsic, mx.expand_dims(uv1, axis=-1)),  # (b, hp, wp, 3, 1)
        axis=-1,
    )  # (b, hp, wp, 3xyz)

    # cam coord -> world coord
    rotation = H_c2w[..., :3, :3].reshape(b, 1, 1, 3, 3)  # (b, 1, 1, 3, 3)
    ray_direction_w = mx.squeeze(
        mx.matmul(rotation, mx.expand_dims(ray_direction_c, axis=-1)),  # (b, hp, wp, 3, 1)
        axis=-1,
    )  # (b, hp, wp, 3xyz), not normalized
    ray_origin_w = mx.broadcast_to(H_c2w[..., :3, 3].reshape(b, 1, 1, 3), (b, hp, wp, 3))  # (b, hp, wp, 3xyz)

    ray_direction_w = ray_direction_w / mx.linalg.norm(ray_direction_w, axis=-1, keepdims=True)  # (b, hp, wp, 3xyz)

    return ray_origin_w, ray_direction_w


def _get_plucker_representation(
    ray_origin: mx.array,  # (*, 3xyz)
    ray_direction: mx.array,  # (*, 3xyz)
) -> mx.array:
    """Plucker coordinates of a ray. Mirrors ``plibs.utils.get_plucker_representation``.

    Args:
        ray_origin:
            (*, 3xyz), Ray origin.
        ray_direction:
            (*, 3xyz), Ray direction, normalized.

    Returns:
        (*, 6), ``(ro x rd, rd)``.
    """
    roxrd = mx.linalg.cross(ray_origin, ray_direction, axis=-1)  # (*, 3)
    return mx.concatenate([roxrd, ray_direction], axis=-1)  # (*, 6)


class MLXDinov2(nn.Module):
    """MLX mirror of lito.models.dino.Dinov2.

    Holds the MLX DINOv2 backbone as ``self.model`` so the torch state-dict
    prefix ``dinov2_model.model.X`` maps to MLX ``dinov2_model.model.X`` without
    any key remapping in the converter.

    Args:
        embed_dim: Token feature dimension (1024 for ViT-L).
        patch_size: Patch / Conv2d kernel-and-stride size (14).
        num_heads: Number of attention heads (16 for ViT-L).
        num_blocks: Number of transformer blocks (24 for ViT-L).
        num_register_tokens: Number of register tokens (4 for *_reg variants, 0 otherwise).
        target_ph: Patch grid height for the prebaked pos_embed.
        target_pw: Patch grid width for the prebaked pos_embed.
        layer_idxs: Indices of blocks to capture as intermediate outputs. Negative
            indices are normalised to non-negative on construction.
        normalize: When True, apply the backbone's final LayerNorm to each captured
            layer output (matches ``Dinov2.normalize=True``).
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
        layer_idxs: T.Sequence[int],
        normalize: bool = False,
        mlp_ratio: float = 4.0,
        eps: float = 1e-6,
    ):
        super().__init__()
        self.model = MLXDinoViT(
            embed_dim=embed_dim,
            patch_size=patch_size,
            num_heads=num_heads,
            num_blocks=num_blocks,
            num_register_tokens=num_register_tokens,
            target_ph=target_ph,
            target_pw=target_pw,
            mlp_ratio=mlp_ratio,
            eps=eps,
        )
        self.feature_dim = embed_dim
        self.patch_size = patch_size
        self.num_layers = num_blocks
        self.num_cls_tokens = 1
        self.num_register_tokens = num_register_tokens
        self.normalize = normalize
        self.layer_idxs = [i % num_blocks for i in layer_idxs]

    def __call__(self, premultiplied_rgb: mx.array) -> T.Dict[str, T.Any]:
        """Run the DINOv2 backbone and split the captured layers into cls/reg/patch.

        Args:
            premultiplied_rgb: Premultiplied RGB image, NCHW. (b, 3, h, w) [0, 1]

        Returns:
            Dict with:
              * ``cls_tokens`` — list of (b, 1, d), one per requested layer
              * ``reg_tokens`` — list of (b, num_reg, d), one per requested layer
              * ``patch_tokens`` — list of (b, num_patches, d), one per requested layer
              * ``ph`` — patch grid height (int)
              * ``pw`` — patch grid width (int)
        """
        x = _imagenet_normalize_nchw(premultiplied_rgb)  # (b, 3, h, w)

        h, w = premultiplied_rgb.shape[2], premultiplied_rgb.shape[3]
        ph = h // self.patch_size
        pw = w // self.patch_size

        outputs = self.model.get_intermediate_layers(x, self.layer_idxs)  # list of (b, n, d)
        if self.normalize:
            outputs = [self.model.norm(out) for out in outputs]

        n_extra = self.num_cls_tokens + self.num_register_tokens
        cls_tokens = [out[:, : self.num_cls_tokens] for out in outputs]  # list of (b, 1, d)
        reg_tokens = [out[:, self.num_cls_tokens : n_extra] for out in outputs]  # list of (b, num_reg, d)
        patch_tokens = [out[:, n_extra:] for out in outputs]  # list of (b, ph*pw, d)

        return {
            "cls_tokens": cls_tokens,
            "reg_tokens": reg_tokens,
            "patch_tokens": patch_tokens,
            "ph": ph,
            "pw": pw,
        }


class MLXSpatialDinov2(nn.Module):
    """MLX inference port of lito.models.dino.SpatialDinov2.

    Mirrors the inference path used by ``LiToDiTTrainer.get_image_conditioning``:
    ImageNet normalize → MLXDinoViT → cls/reg/patch slicing → multi-layer concat
    along feature dim → optional non-affine concat LayerNorm → optional learnable
    Conv2d branch (rgb / alpha) with optional LayerNorm → optional patch-center
    ray embedding → learnable_paddings prepended to the combined additional
    features → dino+additional concat along feature dim → optional joint LayerNorm.

    Token order at the output: ``[cls?, registers?, patches]`` (matches torch).
    Feature order: ``[dino_features (concat of layer_idxs), learnable_features,
    ray_origin_w?, plucker?]`` — the ray order matches torch's
    ``SpatialDinov2.forward``, which appends pinhole before plucker.

    The positional embedding inside the wrapped backbone is **prebaked** for one
    specific patch grid ``(target_ph, target_pw)``. Caller must resize input
    images to ``(target_ph * patch_size, target_pw * patch_size)`` before
    calling — there is no ``resize_input`` in the MLX path because MLX does not
    have a bilinear interpolate op; resize lives in the trainer's torch step.
    When either ray flag is set, the ``intrinsic`` passed to ``__call__`` must
    likewise already be rescaled to that resized resolution.

    Args:
        embed_dim: DINOv2 backbone dim (1024 for ViT-L).
        patch_size: DINOv2 patch size (14).
        num_heads: Number of DINOv2 attention heads (16 for ViT-L).
        num_blocks: Number of DINOv2 blocks (24 for ViT-L).
        num_register_tokens: Number of register tokens (4 for *_reg, 0 otherwise).
        target_ph: Patch grid height for the prebaked pos_embed.
        target_pw: Patch grid width for the prebaked pos_embed.
        dino_layer_idxs: Block indices to concatenate along feature dim.
        dino_normalize_tokens: Apply backbone LayerNorm to each captured layer.
        dino_normalize_concat_tokens: Apply non-affine LayerNorm to the
            concatenated dino feature (matches ``F.layer_norm(x, x.shape[-1:])``).
        dino_use_cls: Include the CLS token in the output sequence.
        dino_use_registers: Include register tokens in the output sequence.
        learnable_model_type: ``"linear"`` (Conv2d) or ``"none"``.
        learnable_in_channels: Conv2d input channels (3 for rgb, 4 for rgb+alpha, ...).
        learnable_out_channels: Conv2d output channels.
        learnable_input_types: Sequence of ``"rgb"`` / ``"alpha"`` / ``"plucker"``
            indicating which channels are concatenated along the channel dim
            before the Conv2d. Must match ``learnable_in_channels``. ``xyz_w`` /
            ``hit`` are not supported.
        learnable_add_layer_norm: Apply LayerNorm to the Conv2d output.
        learnable_model_first_transforms_rgb: ImageNet-normalize RGB before
            feeding it to the learnable Conv2d.
        learnable_add_joint_layernorm: Apply LayerNorm to the final
            (dino + additional) concatenated tokens. Sized over the full
            concatenated width, i.e. ``embed_dim * len(dino_layer_idxs)`` plus the
            additional-feature width.
        append_patch_center_plucker: Append the 6-d plucker coordinates of the
            ray through each patch center. Requires ``H_c2w`` / ``intrinsic``.
        append_patch_center_pinhole: Append the 3-d world-space ray origin (the
            camera center) for each patch. Constant across patches of one view
            by construction; it disambiguates the plucker line origin across
            views. Requires ``H_c2w`` / ``intrinsic``.
        mlp_ratio: DINOv2 MLP hidden dim multiplier (4.0).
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
        dino_layer_idxs: T.Sequence[int],
        dino_normalize_tokens: bool,
        dino_normalize_concat_tokens: bool,
        dino_use_cls: bool,
        dino_use_registers: bool,
        learnable_model_type: str,
        learnable_in_channels: int,
        learnable_out_channels: int,
        learnable_input_types: T.Sequence[str],
        learnable_add_layer_norm: bool,
        learnable_model_first_transforms_rgb: bool,
        learnable_add_joint_layernorm: bool,
        append_patch_center_plucker: bool = False,
        append_patch_center_pinhole: bool = False,
        mlp_ratio: float = 4.0,
        eps: float = 1e-6,
    ):
        super().__init__()

        self.dinov2_model = MLXDinov2(
            embed_dim=embed_dim,
            patch_size=patch_size,
            num_heads=num_heads,
            num_blocks=num_blocks,
            num_register_tokens=num_register_tokens,
            target_ph=target_ph,
            target_pw=target_pw,
            layer_idxs=dino_layer_idxs,
            normalize=dino_normalize_tokens,
            mlp_ratio=mlp_ratio,
            eps=eps,
        )

        self.dino_use_cls = dino_use_cls
        self.dino_use_registers = dino_use_registers
        self.dino_normalize_concat_tokens = dino_normalize_concat_tokens

        self.num_extra_tokens = 0
        if dino_use_cls:
            self.num_extra_tokens += self.dinov2_model.num_cls_tokens
        if dino_use_registers:
            self.num_extra_tokens += self.dinov2_model.num_register_tokens

        self.learnable_model_type = learnable_model_type
        self.learnable_input_types = list(learnable_input_types)
        self.learnable_model_first_transforms_rgb = learnable_model_first_transforms_rgb
        self.append_patch_center_plucker = append_patch_center_plucker
        self.append_patch_center_pinhole = append_patch_center_pinhole

        # Reject unsupported input types loudly so we don't silently miscompute.
        for it in self.learnable_input_types:
            if it not in ("rgb", "alpha", "plucker"):
                raise NotImplementedError(
                    f"MLXSpatialDinov2 only supports 'rgb' / 'alpha' / 'plucker' learnable inputs (got {it!r})"
                )

        if learnable_model_type == "linear":
            self.learnable_model = nn.Conv2d(
                in_channels=learnable_in_channels,
                out_channels=learnable_out_channels,
                kernel_size=patch_size,
                stride=patch_size,
            )
            if learnable_add_layer_norm:
                self.learnable_linear_layernorm = nn.LayerNorm(learnable_out_channels, eps=eps, affine=True)
            else:
                self.learnable_linear_layernorm = None
            dim_out_feature = learnable_out_channels
        elif learnable_model_type == "none":
            self.learnable_model = None
            self.learnable_linear_layernorm = None
            dim_out_feature = 0
        else:
            raise NotImplementedError(learnable_model_type)

        # Ray channels widen the additional-feature block, hence learnable_paddings.
        # Order matches torch SpatialDinov2.get_learnable_model: pinhole then plucker.
        if append_patch_center_pinhole:
            dim_out_feature += 3
        if append_patch_center_plucker:
            dim_out_feature += 6

        # learnable_paddings — placeholder for the cls+reg slots in the additional-feature
        # block (learnable Conv2d output plus any ray channels). Loaded from the torch
        # checkpoint by the converter.
        if self.num_extra_tokens > 0 and dim_out_feature > 0:
            self.learnable_paddings = mx.zeros((self.num_extra_tokens, dim_out_feature))  # (n_extra, d_additional)
        else:
            self.learnable_paddings = None

        if learnable_add_joint_layernorm:
            # Sized over the FULL concatenated width, since the joint layernorm runs
            # after the dino+additional concat. The dino part is one embed_dim per
            # requested layer -- layer_idxs concatenate along the feature axis, not the
            # token axis -- so a single-layer config is the only one where embed_dim
            # alone would happen to be right.
            dim_dino = embed_dim * len(dino_layer_idxs)
            self.learnable_joint_layernorm = nn.LayerNorm(dim_dino + dim_out_feature, eps=eps, affine=True)
        else:
            self.learnable_joint_layernorm = None

    def _build_learnable_input(
        self,
        premultiplied_rgb: mx.array,  # (b, 3, h, w) NCHW
        alpha: T.Optional[mx.array],  # (b, 1, h, w) NCHW or None
        plucker: T.Optional[mx.array] = None,  # (b, 6, h, w) NCHW or None
    ) -> mx.array:
        """Stack the learnable-branch inputs along the channel dim.

        Args:
            premultiplied_rgb: (b, 3, h, w) [0, 1]
            alpha: (b, 1, h, w) [0, 1] or None
            plucker: (b, 6, h, w) per-pixel plucker or None

        Returns:
            (b, sum_in_channels, h, w) NCHW
        """
        parts: T.List[mx.array] = []
        for input_type in self.learnable_input_types:
            if input_type == "rgb":
                if self.learnable_model_first_transforms_rgb:
                    parts.append(_imagenet_normalize_nchw(premultiplied_rgb))  # (b, 3, h, w)
                else:
                    parts.append(premultiplied_rgb)  # (b, 3, h, w)
            elif input_type == "alpha":
                assert alpha is not None, "alpha input requested but None passed"
                parts.append(alpha)  # (b, 1, h, w)
            elif input_type == "plucker":
                assert plucker is not None, "plucker input requested but None passed"
                parts.append(plucker)  # (b, 6, h, w)
            else:
                raise NotImplementedError(input_type)
        if len(parts) == 1:
            return parts[0]
        return mx.concatenate(parts, axis=1)  # (b, sum_c, h, w)

    def _forward_learnable_model(
        self,
        b: int,
        ph: int,
        pw: int,
        premultiplied_rgb: mx.array,
        alpha: T.Optional[mx.array],
        plucker: T.Optional[mx.array] = None,
    ) -> mx.array:
        """Run the learnable Conv2d branch.

        Does NOT prepend ``learnable_paddings`` — that happens once in ``__call__``
        over the concatenation of every additional feature (learnable + ray),
        mirroring torch ``SpatialDinov2``.

        Args:
            b: Batch size.
            ph: Patch grid height.
            pw: Patch grid width.
            premultiplied_rgb: (b, 3, h, w) [0, 1] NCHW.
            alpha: (b, 1, h, w) [0, 1] NCHW or None.
            plucker: (b, 6, h, w) per-pixel plucker NCHW or None.

        Returns:
            Learnable tokens. (b, ph*pw, d_learn)
        """
        x_input = self._build_learnable_input(premultiplied_rgb, alpha, plucker)  # (b, c, h, w) NCHW
        x_input = mx.transpose(x_input, axes=(0, 2, 3, 1))  # (b, h, w, c) NHWC for MLX Conv2d
        x_input = self.learnable_model(x_input)  # (b, ph, pw, d_learn) NHWC

        if self.learnable_linear_layernorm is not None:
            x_input = self.learnable_linear_layernorm(x_input)  # (b, ph, pw, d_learn)

        d_learn = x_input.shape[-1]
        x_input = x_input.reshape(b, ph * pw, d_learn)  # (b, ph*pw, d_learn)

        return x_input  # (b, ph*pw, d_learn)

    def compute_pixel_plucker(
        self,
        H_c2w: mx.array,  # (b, 4, 4)
        intrinsic: mx.array,  # (b, 3, 3)
        width_px: int,
        height_px: int,
    ) -> mx.array:
        """Compute the per-PIXEL plucker for the conv branch's ``"plucker"`` input.

        Mirrors ``plibs.utils.generate_camera_rays(offsets="center")`` followed by
        ``get_plucker_representation``, which is what ``SpatialDinov2.forward`` calls
        when it has to build this itself. Pixel ``p``'s ray goes through ``p + 0.5``.

        Torch builds this AFTER its resize, from the rescaled intrinsic, so the rays
        are exact on the target grid rather than a bilinear interpolation of
        full-resolution ones. The MLX path has no resize at all, so "after the resize"
        is simply "at the resolution the caller handed us" — provided the caller also
        handed the matching rescaled intrinsic.

        Computed in float32 for the same reason as ``compute_patch_center_plucker``.

        Args:
            H_c2w:
                (b, 4, 4), Camera-to-world homogeneous matrices.
            intrinsic:
                (b, 3, 3), Camera intrinsics at ``(height_px, width_px)``.
            width_px:
                Image width in pixels.
            height_px:
                Image height in pixels.

        Returns:
            (b, 6, height_px, width_px), channel-first to match the other conv inputs.
        """
        b = H_c2w.shape[0]

        H_c2w = H_c2w.astype(mx.float32)  # (b, 4, 4)
        intrinsic = intrinsic.astype(mx.float32)  # (b, 3, 3)

        us = mx.arange(width_px, dtype=mx.float32) + 0.5  # (w,) pixel centers
        vs = mx.arange(height_px, dtype=mx.float32) + 0.5  # (h,)
        U, V = mx.meshgrid(us, vs, indexing="xy")  # (h, w)
        uv = mx.stack([U, V], axis=-1)  # (h, w, 2uv)

        ro_w, rd_w = _generate_camera_rays_from_uv(
            H_c2w=H_c2w,  # (b, 4, 4)
            intrinsic=intrinsic,  # (b, 3, 3)
            uv=mx.broadcast_to(uv, (b, height_px, width_px, 2)),  # (b, h, w, 2uv)
        )  # (b, h, w, 3xyz)

        plucker = _get_plucker_representation(
            ray_origin=ro_w,  # (b, h, w, 3xyz)
            ray_direction=rd_w,  # (b, h, w, 3xyz)
        )  # (b, h, w, 6)
        return mx.transpose(plucker, axes=(0, 3, 1, 2))  # (b, 6, h, w)

    def compute_patch_center_plucker(
        self,
        H_c2w: mx.array,  # (b, 4, 4)
        intrinsic: mx.array,  # (b, 3, 3)
        feature_map_width_px: int,
        feature_map_height_px: int,
        patch_size: int,
    ) -> T.Dict[str, mx.array]:
        """Compute the world-space ray through each patch center.

        Mirrors ``SpatialDinov2.compute_patch_center_plucker``. Runs entirely in
        float32 regardless of the module's compute dtype: the torch reference is
        wrapped in ``plibs.linalg_utils.disable_tf32_and_autocast``, so it always
        computes in the input dtype (fp32) even under bf16 autocast. Matching that
        also keeps the plucker moment ``ro x rd`` — a difference of products of
        world coordinates — out of fp16, where it would lose most of its
        significant digits.

        Args:
            H_c2w:
                (b, 4, 4), Camera-to-world homogeneous matrices.
            intrinsic:
                (b, 3, 3), Camera intrinsics at the resolution the feature map was
                built from, i.e. already rescaled by the caller's resize.
            feature_map_width_px:
                Feature map's width in patches.
            feature_map_height_px:
                Feature map's height in patches.
            patch_size:
                How many pixels form a patch when the feature map was constructed.

        Returns:
            Dict with:
              * ``plucker`` — (b, hp, wp, 6), ``(ro x rd, rd)``.
              * ``ray_origin_w`` — (b, hp, wp, 3xyz).
              * ``ray_direction_w`` — (b, hp, wp, 3xyz), normalized.
        """
        b = H_c2w.shape[0]
        wp = feature_map_width_px
        hp = feature_map_height_px

        H_c2w = H_c2w.astype(mx.float32)  # (b, 4, 4)
        intrinsic = intrinsic.astype(mx.float32)  # (b, 3, 3)

        # get the uv of the patch centers
        us = mx.arange(wp, dtype=mx.float32)  # (wp,)
        vs = mx.arange(hp, dtype=mx.float32)  # (hp,)
        us = us * patch_size + 0.5 * patch_size  # this accounts for pixel center at x.5
        vs = vs * patch_size + 0.5 * patch_size  # this accounts for pixel center at x.5
        U, V = mx.meshgrid(us, vs, indexing="xy")  # (hp, wp)
        uv = mx.stack([U, V], axis=-1)  # (hp, wp, 2uv)

        # compute ray direction and ray origin of the patch centers
        ro_w, rd_w = _generate_camera_rays_from_uv(
            H_c2w=H_c2w,  # (b, 4, 4)
            intrinsic=intrinsic,  # (b, 3, 3)
            uv=mx.broadcast_to(uv, (b, hp, wp, 2)),  # (b, hp, wp, 2uv)
        )  # (b, hp, wp, 3xyz)

        # compute ray embedding
        plucker = _get_plucker_representation(
            ray_origin=ro_w,  # (b, hp, wp, 3xyz)
            ray_direction=rd_w,  # (b, hp, wp, 3xyz)
        )  # (b, hp, wp, 6)

        return {
            "plucker": plucker,  # (b, hp, wp, 6)
            "ray_origin_w": ro_w,  # (b, hp, wp, 3xyz)
            "ray_direction_w": rd_w,  # (b, hp, wp, 3xyz)  normalized
        }

    def __call__(
        self,
        premultiplied_rgb: mx.array,  # (b, 3, h, w) [0, 1] NCHW or (*b_shape, 3, h, w)
        alpha: T.Optional[mx.array] = None,  # (b, 1, h, w) [0, 1] or (*b_shape, 1, h, w)
        plucker: T.Optional[mx.array] = None,  # (*b_shape, 6, h, w)
        H_c2w: T.Optional[mx.array] = None,  # (*b_shape, 4, 4)
        intrinsic: T.Optional[mx.array] = None,  # (*b_shape, 3, 3)
        drop_camera: T.Optional[mx.array] = None,  # broadcastable to b_shape, bool
    ) -> T.Dict[str, T.Any]:
        """Forward pass.

        Args:
            premultiplied_rgb: Premultiplied RGB, NCHW. ``(*b_shape, 3, h, w)``,
                arbitrary leading batch dims (e.g. ``(b, q, 3, h, w)``).
            alpha: Optional alpha map, NCHW. ``(*b_shape, 1, h, w)``. Required
                when ``"alpha"`` is in ``learnable_input_types``.
            plucker: Optional per-PIXEL plucker, NCHW. ``(*b_shape, 6, h, w)``.
                Required when ``"plucker"`` is in ``learnable_input_types``. Must
                already be at the resolution of ``premultiplied_rgb``, since the MLX
                path has no ``resize_input`` to carry it along.
            H_c2w: ``(*b_shape, 4, 4)`` camera pose in world coordinates. Required
                when either ``append_patch_center_*`` flag is set.
            intrinsic: ``(*b_shape, 3, 3)`` camera intrinsic, at the resolution of
                ``premultiplied_rgb``. Since the MLX path has no ``resize_input``,
                the caller owns the rescale that torch does internally.
                Required when either ``append_patch_center_*`` flag is set.
            drop_camera: bool array broadcastable to ``b_shape``, True where every
                camera-derived feature (the ``plucker`` input and the appended
                patch-center ray channels) is zeroed for that element. None drops
                nothing. Pass ``(b, 1)`` to drop a whole sample across its q views.
                ``ray_info`` is NOT masked — it stays the true geometry, matching torch.

        Returns:
            Dict with:
              * ``out_tokens`` — ``(*b_shape, n_extra + ph*pw, d)`` token features.
              * ``ph`` — patch grid height (int).
              * ``pw`` — patch grid width (int).
              * ``num_extra_tokens`` — number of cls + register slots prepended (int).
              * ``ray_info`` — dict of ``plucker`` ``(*b_shape, ph, pw, 6)``,
                ``ray_origin_w`` / ``ray_direction_w`` ``(*b_shape, ph, pw, 3)``,
                or None when no ray flag is set.
        """
        b_shape = premultiplied_rgb.shape[:-3]
        c, h, w = premultiplied_rgb.shape[-3], premultiplied_rgb.shape[-2], premultiplied_rgb.shape[-1]
        assert c == 3, f"premultiplied_rgb must have 3 channels, got {c}"

        b = 1
        for s in b_shape:
            b *= s
        premultiplied_rgb = premultiplied_rgb.reshape(b, c, h, w)  # (b_flat, 3, h, w)
        if alpha is not None:
            assert alpha.shape[:-3] == b_shape, (alpha.shape, b_shape)
            assert alpha.shape[-3] == 1, alpha.shape
            alpha = alpha.reshape(b, 1, h, w)  # (b_flat, 1, h, w)
        if plucker is not None:
            assert plucker.shape == (*b_shape, 6, h, w), (plucker.shape, (*b_shape, 6, h, w))
            plucker = plucker.reshape(b, 6, h, w)  # (b_flat, 6, h, w)

        # Flatten the drop mask the same way as the inputs so it lines up with the
        # (b, ...) working shape used from here on.
        if drop_camera is not None:
            assert drop_camera.dtype == mx.bool_, drop_camera.dtype
            keep_camera = mx.broadcast_to(~drop_camera, b_shape).reshape(b)  # (b,) bool
        else:
            keep_camera = None

        # Does the conv branch want a per-pixel plucker we have to build ourselves?
        # A caller-supplied `plucker` wins, so this stays an "if not given" fallback,
        # matching torch SpatialDinov2.forward.
        build_pixel_plucker = (
            self.learnable_model is not None and "plucker" in self.learnable_input_types and plucker is None
        )

        if self.append_patch_center_plucker or self.append_patch_center_pinhole or build_pixel_plucker:
            assert H_c2w is not None and H_c2w.shape == (*b_shape, 4, 4), (
                f"H_c2w {None if H_c2w is None else H_c2w.shape} != {(*b_shape, 4, 4)}"
            )
            assert intrinsic is not None and intrinsic.shape == (*b_shape, 3, 3), (
                f"intrinsic {None if intrinsic is None else intrinsic.shape} != {(*b_shape, 3, 3)}"
            )
            H_c2w = H_c2w.reshape(b, 4, 4)  # (b_flat, 4, 4)
            intrinsic = intrinsic.reshape(b, 3, 3)  # (b_flat, 3, 3)

        if build_pixel_plucker:
            plucker = self.compute_pixel_plucker(
                H_c2w=H_c2w,  # (b, 4, 4)
                intrinsic=intrinsic,  # (b, 3, 3) at this resolution
                width_px=w,
                height_px=h,
            ).astype(premultiplied_rgb.dtype)  # (b, 6, h, w)

        # `mx.where` rather than a multiply, matching torch: a multiply would turn a
        # non-finite plucker into nan instead of masking it.
        if keep_camera is not None and plucker is not None:
            plucker = mx.where(
                keep_camera.reshape(b, 1, 1, 1),  # (b, 1, 1, 1)
                plucker,  # (b, 6, h, w)
                mx.zeros_like(plucker),  # (b, 6, h, w)
            )  # (b, 6, h, w)

        # ---- DINOv2 branch ----
        dino_out = self.dinov2_model(premultiplied_rgb)
        ph = dino_out["ph"]
        pw = dino_out["pw"]

        out_feature_parts: T.List[mx.array] = []
        if self.dino_use_cls:
            cls_tokens = dino_out["cls_tokens"]  # list of (b, 1, d)
            out_feature_parts.append(
                mx.concatenate(cls_tokens, axis=-1) if len(cls_tokens) > 1 else cls_tokens[0]
            )  # (b, 1, d * n_layer)
        if self.dino_use_registers:
            reg_tokens = dino_out["reg_tokens"]  # list of (b, num_reg, d)
            out_feature_parts.append(
                mx.concatenate(reg_tokens, axis=-1) if len(reg_tokens) > 1 else reg_tokens[0]
            )  # (b, num_reg, d * n_layer)
        patch_tokens = dino_out["patch_tokens"]  # list of (b, ph*pw, d)
        out_feature_parts.append(
            mx.concatenate(patch_tokens, axis=-1) if len(patch_tokens) > 1 else patch_tokens[0]
        )  # (b, ph*pw, d * n_layer)

        out_feature = (
            mx.concatenate(out_feature_parts, axis=-2) if len(out_feature_parts) > 1 else out_feature_parts[0]
        )  # (b, n_extra + ph*pw, d * n_layer)

        if self.dino_normalize_concat_tokens:
            out_feature = _layer_norm_nonaffine(out_feature)  # (b, n_extra + ph*pw, d * n_layer)

        # ---- Learnable branch ----
        additional_features: T.List[mx.array] = []
        if self.learnable_model is not None:
            additional_features.append(
                self._forward_learnable_model(
                    b=b,
                    ph=ph,
                    pw=pw,
                    premultiplied_rgb=premultiplied_rgb,
                    alpha=alpha,
                    plucker=plucker,
                )
            )  # (b, ph*pw, d_learn)

        # ---- Patch-center ray branch ----
        if self.append_patch_center_plucker or self.append_patch_center_pinhole:
            ray_info = self.compute_patch_center_plucker(
                H_c2w=H_c2w,  # (b, 4, 4)
                intrinsic=intrinsic,  # (b, 3, 3) already rescaled by the caller
                feature_map_width_px=pw,
                feature_map_height_px=ph,
                patch_size=self.dinov2_model.patch_size,
            )

            ray_embedding: T.List[mx.array] = []
            if self.append_patch_center_pinhole:
                ray_embedding.append(ray_info["ray_origin_w"].reshape(b, ph * pw, 3))  # (b, ph*pw, 3)
            if self.append_patch_center_plucker:
                ray_embedding.append(ray_info["plucker"].reshape(b, ph * pw, 6))  # (b, ph*pw, 6)
            ray_embedding = (
                mx.concatenate(ray_embedding, axis=-1) if len(ray_embedding) > 1 else ray_embedding[0]
            )  # (b, ph*pw, d_ray)
            if keep_camera is not None:
                ray_embedding = mx.where(
                    keep_camera.reshape(b, 1, 1),  # (b, 1, 1)
                    ray_embedding,  # (b, ph*pw, d_ray)
                    mx.zeros_like(ray_embedding),  # (b, ph*pw, d_ray)
                )  # (b, ph*pw, d_ray)
            # Geometry is computed in fp32 (see compute_patch_center_plucker); rejoin
            # the feature dtype so the concat below does not silently upcast every token.
            additional_features.append(ray_embedding.astype(out_feature.dtype))  # (b, ph*pw, d_ray)

            # reshape back to (*b_shape, ph, pw, d)
            ray_info = {
                key: arr.reshape(*b_shape, ph, pw, arr.shape[-1]) for key, arr in ray_info.items()
            }  # (*b_shape, ph, pw, d)
        else:
            ray_info = None

        # ---- Combine ----
        if len(additional_features) > 0:
            additional = (
                mx.concatenate(additional_features, axis=-1) if len(additional_features) > 1 else additional_features[0]
            )  # (b, ph*pw, d_additional)

            if self.learnable_paddings is not None:
                paddings = mx.broadcast_to(
                    self.learnable_paddings.astype(additional.dtype),
                    (b, self.num_extra_tokens, additional.shape[-1]),
                )  # (b, n_extra, d_additional)
                additional = mx.concatenate([paddings, additional], axis=1)  # (b, n_extra + ph*pw, d_additional)

            out_feature = mx.concatenate(
                [out_feature, additional], axis=-1
            )  # (b, n_extra + ph*pw, d_dino + d_additional)

        if self.learnable_joint_layernorm is not None:
            out_feature = self.learnable_joint_layernorm(out_feature)  # (b, n_extra + ph*pw, d)

        # Restore leading batch dims.
        out_feature = out_feature.reshape(*b_shape, *out_feature.shape[1:])  # (*b_shape, n_extra + ph*pw, d)

        return {
            "out_tokens": out_feature,
            "ph": ph,
            "pw": pw,
            "num_extra_tokens": self.num_extra_tokens,
            "ray_info": ray_info,
        }
