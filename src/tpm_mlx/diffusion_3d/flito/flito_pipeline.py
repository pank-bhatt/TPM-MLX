# Copyright (C) 2026 Apple Inc. All Rights Reserved.
# Adapted for TPM-MLX native Apple Silicon inference.

"""Native MLX Apple FLiTo Image-to-3D Pipeline (1-step / 4-step iMeanFlow -> 3DGS + SDF Mesh)."""

from __future__ import annotations

import gc
import logging
import os
import re
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import mlx.core as mx
from mlx import nn as mx_nn
import mlx.utils as mlx_utils
import numpy as np
from PIL import Image, ImageOps
import torch
import torch.nn.functional as F

from tpm_mlx.diffusion_3d.flito.dit_imf import MultiHeadFullSelfDiffusionTransformer
from tpm_mlx.diffusion_3d.flito.gaussian_decoder import (
    MLXGaussianDecoderXv,
    MLXOutputMLP,
    MLXSPointPerceiverEncoder,
    MLXSPointPerceiverEncoderBlock,
)
from tpm_mlx.diffusion_3d.flito.layers import FourierEmbed
from tpm_mlx.diffusion_3d.flito.sdf_mesh_decoder import FLiToMeshDecoder
from tpm_mlx.diffusion_3d.flito.spatial_dino import MLXSpatialDinov2
from tpm_mlx.diffusion_3d.flito.splat_io import save_gaussians_ply, save_gaussians_spz
from tpm_mlx.diffusion_3d.flito.voxel_decoder import (
    SparseStructureDecoder,
    SSLatentDecoder,
    build_voxel_infos_for_mlx,
    occ_grid_to_coords,
)
from tpm_mlx.utils import get_active_memory_gb, reclaim_metal_memory

logger = logging.getLogger(__name__)

FLITO_HF_REPO = "apple/FLiTo"
FLITO_HF_REVISION = "v1.0"
TRELLIS_SS_REPO = "microsoft/TRELLIS-image-large"
TRELLIS_SS_FILE = "ckpts/ss_dec_conv3d_16l8_fp16.safetensors"

_VARIANT_FILES = {
    "1step": "flito_1step.ckpt",
    "flito_1step": "flito_1step.ckpt",
    "4step": "flito_4step_dmdinit.ckpt",
    "4step-dmd": "flito_4step_dmdinit.ckpt",
    "flito_4step_dmdinit": "flito_4step_dmdinit.ckpt",
    "4step-mf": "flito_4step_mfinit.ckpt",
    "flito_4step_mfinit": "flito_4step_mfinit.ckpt",
}

_IMF_TIME_EMBED_RE = re.compile(r"^(time_embedder_dict\.[^.]+\.mlp)\.(\d+)\.(weight|bias)$")
_IMF_ADALN_RE = re.compile(r"^(adaln_mlp_dict\.[^.]+)\.(\d+)\.(weight|bias)$")


def is_flito_model(model_id: Optional[str]) -> bool:
    """Returns True if `model_id` refers to an Apple FLiTo model variant."""
    if not model_id:
        return False
    return "flito" in str(model_id).lower()


def _resolve_variant_filename(model_id: str) -> Tuple[str, int]:
    """Maps a model ID like `apple/FLiTo:4step-dmd` -> `(ckpt_filename, default_steps)`."""
    raw = str(model_id).strip()
    if ":" in raw:
        tag = raw.split(":", 1)[1].strip().lower()
    else:
        tag = raw.lower()
    for key, fname in _VARIANT_FILES.items():
        if key == tag or key in tag:
            steps = 4 if "4step" in fname else 1
            return fname, steps
    return "flito_1step.ckpt", 1


def _find_local_file(filename: str) -> Optional[Path]:
    """Searches TPM_FLITO_MODEL_DIR and TPM_EXTRA_MODELS_DIRS for a checkpoint file."""
    candidates: List[Path] = []
    env_dir = os.environ.get("TPM_FLITO_MODEL_DIR", "").strip()
    if env_dir:
        p = Path(env_dir).expanduser()
        if p.is_file() and p.name == filename:
            return p
        candidates.append(p / filename)
    extra = os.environ.get("TPM_EXTRA_MODELS_DIRS", "").strip()
    if extra:
        for d in extra.split(os.pathsep):
            if d.strip():
                base = Path(d.strip()).expanduser()
                candidates.append(base / "FLiTo" / filename)
                candidates.append(base / filename)
    for c in candidates:
        if c.is_file():
            return c
    return None


def _resolve_flito_checkpoint(model_id: str) -> Tuple[Path, int]:
    raw_path = Path(str(model_id)).expanduser()
    if raw_path.is_file():
        steps = 4 if "4step" in raw_path.name.lower() else 1
        return raw_path, steps
    fname, default_steps = _resolve_variant_filename(model_id)
    local = _find_local_file(fname)
    if local is not None:
        return local, default_steps
    from huggingface_hub import hf_hub_download

    try:
        p = hf_hub_download(repo_id=FLITO_HF_REPO, filename=fname, revision=FLITO_HF_REVISION, local_files_only=True)
        return Path(p), default_steps
    except Exception:
        p = hf_hub_download(repo_id=FLITO_HF_REPO, filename=fname, revision=FLITO_HF_REVISION)
        return Path(p), default_steps


def _resolve_optional_voxel_ckpt() -> Optional[Path]:
    fname = "lito_new_ft_voxel.ckpt"
    local = _find_local_file(fname)
    if local is not None:
        return local
    from huggingface_hub import hf_hub_download

    try:
        return Path(hf_hub_download(repo_id=FLITO_HF_REPO, filename=fname, revision=FLITO_HF_REVISION, local_files_only=True))
    except Exception:
        return None


def _resolve_ss_decoder_weights() -> Path:
    from huggingface_hub import hf_hub_download

    try:
        return Path(hf_hub_download(repo_id=TRELLIS_SS_REPO, filename=TRELLIS_SS_FILE, local_files_only=True))
    except Exception:
        return Path(hf_hub_download(repo_id=TRELLIS_SS_REPO, filename=TRELLIS_SS_FILE))


# ---------------------------------------------------------------------------
# Direct PyTorch Checkpoint -> MLX Builders
# ---------------------------------------------------------------------------

def _t2mx(t: torch.Tensor) -> mx.array:
    return mx.array(t.detach().cpu().float().numpy())


def _prebake_pos_embed(
    pos_embed: torch.Tensor,
    target_ph: int,
    target_pw: int,
    interpolate_offset: float,
    interpolate_antialias: bool,
) -> torch.Tensor:
    d = pos_embed.shape[2]
    n_patches = pos_embed.shape[1] - 1
    sqrt_n = int(round(n_patches ** 0.5))
    cls_pe = pos_embed[:, :1]
    patch_pe = pos_embed[:, 1:].reshape(1, sqrt_n, sqrt_n, d).permute(0, 3, 1, 2)
    kwargs: Dict[str, Any] = {}
    if interpolate_offset:
        kwargs["scale_factor"] = (
            float(target_pw + interpolate_offset) / sqrt_n,
            float(target_ph + interpolate_offset) / sqrt_n,
        )
    else:
        kwargs["size"] = (target_ph, target_pw)
    patch_pe = F.interpolate(patch_pe.float(), mode="bicubic", antialias=interpolate_antialias, **kwargs).to(pos_embed.dtype)
    patch_pe = patch_pe.permute(0, 2, 3, 1).reshape(1, target_ph * target_pw, d)
    return torch.cat([cls_pe, patch_pe], dim=1)


def _build_mlx_spatial_dino(
    state_dict: Dict[str, torch.Tensor],
    cond_height: int = 518,
    cond_width: int = 518,
) -> MLXSpatialDinov2:
    patch_size = 14
    target_ph = cond_height // patch_size
    target_pw = cond_width // patch_size

    dino_torch = torch.hub.load(
        "facebookresearch/dinov2:main",
        "dinov2_vitl14_reg",
        pretrained=True,
        skip_validation=True,
    )
    dino_torch.eval()
    dsd = dino_torch.state_dict()

    model = MLXSpatialDinov2(
        embed_dim=1024,
        patch_size=patch_size,
        num_heads=16,
        num_blocks=24,
        num_register_tokens=4,
        target_ph=target_ph,
        target_pw=target_pw,
        dino_layer_idxs=[4, 11, 17, 23],
        dino_normalize_tokens=False,
        dino_normalize_concat_tokens=True,
        dino_use_cls=True,
        dino_use_registers=True,
        learnable_model_type="linear",
        learnable_in_channels=4,
        learnable_out_channels=1024,
        learnable_input_types=("rgb", "alpha"),
        learnable_add_layer_norm=False,
        learnable_model_first_transforms_rgb=True,
        learnable_add_joint_layernorm=False,
        append_patch_center_plucker=False,
        append_patch_center_pinhole=False,
    )

    pos_baked = _prebake_pos_embed(
        dsd["pos_embed"],
        target_ph=target_ph,
        target_pw=target_pw,
        interpolate_offset=float(getattr(dino_torch, "interpolate_offset", 0.1)),
        interpolate_antialias=bool(getattr(dino_torch, "interpolate_antialias", False)),
    )

    pairs: List[Tuple[str, mx.array]] = [
        ("dinov2_model.model.cls_token", _t2mx(dsd["cls_token"])),
        ("dinov2_model.model.pos_embed", _t2mx(pos_baked)),
        ("dinov2_model.model.patch_embed.proj.weight", _t2mx(dsd["patch_embed.proj.weight"].permute(0, 2, 3, 1).contiguous())),
        ("dinov2_model.model.patch_embed.proj.bias", _t2mx(dsd["patch_embed.proj.bias"])),
        ("dinov2_model.model.norm.weight", _t2mx(dsd["norm.weight"])),
        ("dinov2_model.model.norm.bias", _t2mx(dsd["norm.bias"])),
    ]
    if "register_tokens" in dsd:
        pairs.append(("dinov2_model.model.register_tokens", _t2mx(dsd["register_tokens"])))

    for i in range(24):
        p = f"blocks.{i}."
        mp = f"dinov2_model.model.{p}"
        pairs += [
            (mp + "norm1.weight", _t2mx(dsd[p + "norm1.weight"])),
            (mp + "norm1.bias", _t2mx(dsd[p + "norm1.bias"])),
            (mp + "attn.linear_qkv.weight", _t2mx(dsd[p + "attn.qkv.weight"])),
            (mp + "attn.linear_qkv.bias", _t2mx(dsd[p + "attn.qkv.bias"])),
            (mp + "attn.linear_out.weight", _t2mx(dsd[p + "attn.proj.weight"])),
            (mp + "attn.linear_out.bias", _t2mx(dsd[p + "attn.proj.bias"])),
            (mp + "ls1.gamma", _t2mx(dsd[p + "ls1.gamma"])),
            (mp + "norm2.weight", _t2mx(dsd[p + "norm2.weight"])),
            (mp + "norm2.bias", _t2mx(dsd[p + "norm2.bias"])),
            (mp + "mlp.fc1.weight", _t2mx(dsd[p + "mlp.fc1.weight"])),
            (mp + "mlp.fc1.bias", _t2mx(dsd[p + "mlp.fc1.bias"])),
            (mp + "mlp.fc2.weight", _t2mx(dsd[p + "mlp.fc2.weight"])),
            (mp + "mlp.fc2.bias", _t2mx(dsd[p + "mlp.fc2.bias"])),
            (mp + "ls2.gamma", _t2mx(dsd[p + "ls2.gamma"])),
        ]

    # Learnable RGBA conv + padding tokens from flito checkpoint
    lm_w = state_dict["patch_encoder.learnable_model.weight"].permute(0, 2, 3, 1).contiguous()
    pairs += [
        ("learnable_model.weight", _t2mx(lm_w)),
        ("learnable_model.bias", _t2mx(state_dict["patch_encoder.learnable_model.bias"])),
        ("learnable_paddings", _t2mx(state_dict["patch_encoder.learnable_paddings"])),
    ]

    model.load_weights(pairs)
    mx.eval(model.parameters())
    del dino_torch, dsd
    return model


def _build_mlx_dit_imf(
    state_dict: Dict[str, torch.Tensor],
    hp: Dict[str, Any],
    compute_dtype: mx.Dtype = mx.float16,
) -> MultiHeadFullSelfDiffusionTransformer:
    params = dict(hp["velocity_estimator_config"]["params"])
    num_latent = int(hp.get("num_latent", 8192))

    # Pick EMA weights if available (Apple demo always samples EMA)
    if any(k.startswith("velocity_estimator_ema.module.") for k in state_dict):
        prefix = "velocity_estimator_ema.module."
    else:
        prefix = "velocity_estimator."

    z_proj_w = state_dict[prefix + "z_proj.weight"]
    dim_latent = int(z_proj_w.shape[1]) // int(params.get("patch_size", 1))
    dim_hidden = int(params["dim_hidden"])
    use_swiglu = bool(params.get("use_swiglu", True))

    # Recover exact mlp_ratio from block 0 weight shape if SwiGLU
    mlp_ratio = float(params.get("mlp_ratio", 3.0))
    if use_swiglu and (prefix + "shared_blocks.0.mlp.w1.weight") in state_dict:
        swiglu_h = int(state_dict[prefix + "shared_blocks.0.mlp.w1.weight"].shape[0])
        for cand in (4.0, 3.0, 2.0, 8.0 / 3.0, 6.0):
            test_h = int(2 * int(dim_hidden * cand) / 3)
            test_h = 256 * ((test_h + 256 - 1) // 256)
            if test_h == swiglu_h:
                mlp_ratio = cand
                break

    model = MultiHeadFullSelfDiffusionTransformer(
        num_latent=num_latent,
        dim_latent=dim_latent,
        dim_hidden=dim_hidden,
        dim_cond_token=params.get("dim_cond_token"),
        patch_size=int(params.get("patch_size", 1)),
        num_time_start_tokens=int(params.get("num_time_start_tokens", 0)),
        num_time_end_tokens=int(params.get("num_time_end_tokens", 0)),
        num_time_delta_tokens=int(params.get("num_time_delta_tokens", 0)),
        num_cfg_scale_tokens=int(params.get("num_cfg_scale_tokens", 0)),
        num_cfg_start_time_tokens=int(params.get("num_cfg_start_time_tokens", 0)),
        num_cfg_end_time_tokens=int(params.get("num_cfg_end_time_tokens", 0)),
        use_adaln_time_start=bool(params.get("use_adaln_time_start", False)),
        use_adaln_time_end=bool(params.get("use_adaln_time_end", False)),
        use_adaln_time_delta=bool(params.get("use_adaln_time_delta", False)),
        use_adaln_cfg_scale=bool(params.get("use_adaln_cfg_scale", False)),
        use_adaln_cfg_start_time=bool(params.get("use_adaln_cfg_start_time", False)),
        use_adaln_cfg_end_time=bool(params.get("use_adaln_cfg_end_time", False)),
        num_shared_blocks=int(params["num_shared_blocks"]),
        num_modality_blocks=int(params.get("num_modality_blocks", 0)),
        num_modalities=int(params.get("num_modalities", 1)),
        num_self_heads=int(params["num_self_heads"]),
        use_rmsnorm=bool(params.get("use_rmsnorm", True)),
        use_swiglu=use_swiglu,
        mlp_ratio=mlp_ratio,
        norm_type=str(params.get("norm_type", "rmsnorm")),
        dim_output=dim_latent,
    )

    pairs: List[Tuple[str, mx.array]] = []
    for k, v in state_dict.items():
        if not k.startswith(prefix):
            continue
        rk = k[len(prefix):]
        m = _IMF_TIME_EMBED_RE.match(rk)
        if m:
            p_name, idx_s, suf = m.group(1), int(m.group(2)), m.group(3)
            if idx_s == 0:
                rk = f"{p_name}_linear1.{suf}"
            elif idx_s == 2:
                rk = f"{p_name}_linear2.{suf}"
            else:
                continue
        else:
            m2 = _IMF_ADALN_RE.match(rk)
            if m2:
                p_name, idx_s, suf = m2.group(1), int(m2.group(2)), m2.group(3)
                if idx_s == 1:
                    rk = f"{p_name}.{suf}"
                else:
                    continue
        pairs.append((rk, _t2mx(v)))

    model.load_weights(pairs)
    if compute_dtype != mx.float32:
        model.update(mlx_utils.tree_map(lambda x: x.astype(compute_dtype) if isinstance(x, mx.array) and x.dtype != mx.uint32 else x, model.parameters()))
    mx.eval(model.parameters())
    return model


def _build_mlx_gs_decoder(
    state_dict: Dict[str, torch.Tensor],
    prefix: str = "pretrained_tokenizer.gs_decoder.",
    compute_dtype: mx.Dtype = mx.bfloat16,
) -> MLXGaussianDecoderXv:
    sub = {k[len(prefix):]: v for k, v in state_dict.items() if k.startswith(prefix)}
    xyz_enc = FourierEmbed(
        dim_pos=3,
        include_input=False,
        min_freq_log2=0.0,
        max_freq_log2=12.0,
        num_freqs=32,
        log_sampling=True,
    )
    point_linear = mx_nn.Linear(3 + xyz_enc.dim_out, 512)
    point_mlp = MLXOutputMLP(
        num_layers=1, dim_in=512, dim_hidden=512, dim_out=512, mlp_type="swiglu", mlp_add_bias=False, contract=False
    )
    blocks = [
        MLXSPointPerceiverEncoderBlock(
            dim_latent=512,
            dim_token=32,
            dim_qkv=512,
            cross_attn_type="global",
            self_attn_type="localized_voxel",
            num_self_attn=2,
            num_self_heads=8,
            num_cross_heads=8,
            use_rmsnorm=True,
            mlp_ratio=4.0,
            mlp_type="swiglu",
            linear_in_attn_add_bias=True,
            mlp_add_bias=False,
            add_kv_linear=True,
        )
        for _ in range(6)
    ]
    perceiver = MLXSPointPerceiverEncoder(blocks=blocks)
    gs_shape_mlp = MLXOutputMLP(
        num_layers=1, dim_in=512, dim_hidden=512, dim_out=640, mlp_type="swiglu", mlp_add_bias=False, contract=False
    )
    gs_color_mlp = MLXOutputMLP(
        num_layers=1, dim_in=512, dim_hidden=512, dim_out=3136, mlp_type="swiglu", mlp_add_bias=False, contract=False
    )
    model = MLXGaussianDecoderXv(
        xyz_encoding=xyz_enc,
        point_linear=point_linear,
        point_mlp=point_mlp,
        perceiver=perceiver,
        gs_output_shape_mlp=gs_shape_mlp,
        gs_output_color_mlp=gs_color_mlp,
        gs_expansion_ratio=64,
        given_point_inputs=["xyz", "xyz_encoded"],
    )

    pairs: List[Tuple[str, mx.array]] = []
    for k, v in sub.items():
        rk = k
        for seq_p in ("gs_output_shape_mlp.", "gs_output_color_mlp.", "point_mlp."):
            if rk.startswith(seq_p):
                tail = rk[len(seq_p):]
                if tail.startswith("0."):
                    rk = seq_p + "norms.0." + tail[2:]
                elif tail.startswith("1."):
                    rk = seq_p + "mlps.0." + tail[2:]
                elif tail.startswith("2."):
                    rk = seq_p + "final_layer." + tail[2:]
                break
        if ".w12." in rk:
            half = v.shape[0] // 2
            pairs.append((rk.replace(".w12.", ".w1."), _t2mx(v[:half])))
            pairs.append((rk.replace(".w12.", ".w2."), _t2mx(v[half:])))
        else:
            pairs.append((rk, _t2mx(v)))

    model.load_weights(pairs)
    if compute_dtype != mx.float32:
        model.update(mlx_utils.tree_map(lambda x: x.astype(compute_dtype) if isinstance(x, mx.array) else x, model.parameters()))
    mx.eval(model.parameters())
    return model


def _decode_raw_gaussians(
    shape_out: np.ndarray,
    color_out: np.ndarray,
    init_coord: np.ndarray,
    expansion_ratio: int = 64,
    region_scaling: float = 0.05,
    scaling_scalar: float = 0.01,
    min_scaling: float = 0.001,
    opacity_bias: float = 0.1,
    sh_degree: int = 3,
) -> Dict[str, np.ndarray]:
    """Converts raw MLX Gaussian decoder outputs to physical 3DGS parameters (matches `lito.yaml`)."""
    bm = shape_out.shape[0]
    s = shape_out.reshape(bm, expansion_ratio, 10)  # xyz(3), quat(4), scale_logit(3)
    c = color_out.reshape(bm, expansion_ratio, 49)  # opacity_logit(1), rgb_sh(48)

    # Position offset: (sigmoid(xyz) * 2 - 1) * region_scaling + init_coord
    xyz_raw = s[..., 0:3]
    xyz_sig = 1.0 / (1.0 + np.exp(-np.clip(xyz_raw, -30.0, 30.0)))
    xyz_w = (xyz_sig * 2.0 - 1.0) * region_scaling + init_coord[:, None, :]

    # Normalized quaternion (wxyz)
    q = s[..., 3:7]
    q_norm = np.linalg.norm(q, axis=-1, keepdims=True)
    quat = q / np.maximum(q_norm, 1e-8)

    # Scaling: sigmoid(logit) * scaling_scalar, soft-clamped from below by min_scaling
    sc_raw = s[..., 7:10]
    sc_sig = 1.0 / (1.0 + np.exp(-np.clip(sc_raw, -30.0, 30.0)))
    scaling = np.sqrt((sc_sig * scaling_scalar) ** 2 + min_scaling ** 2)

    # Opacity: sigmoid(logit + bias)
    op_raw = c[..., 0:1] + opacity_bias
    opacity = 1.0 / (1.0 + np.exp(-np.clip(op_raw, -30.0, 30.0)))

    # SH coefficients: (bm, k, 16, 3)
    rgb_sh = c[..., 1:].reshape(bm, expansion_ratio, (sh_degree + 1) ** 2, 3)

    return {
        "xyz_w": xyz_w.reshape(-1, 3).astype(np.float32),
        "quaternion": quat.reshape(-1, 4).astype(np.float32),
        "scaling": scaling.reshape(-1, 3).astype(np.float32),
        "opacity": opacity.reshape(-1, 1).astype(np.float32),
        "rgb_sh": rgb_sh.reshape(-1, (sh_degree + 1) ** 2, 3).astype(np.float32),
    }


def _segment_uniform_border_bg(rgb_np: np.ndarray) -> Optional[np.ndarray]:
    """Flood-fills a uniform solid backdrop (e.g. pure-black space or studio white) touching image borders."""
    import cv2

    if rgb_np.ndim != 3 or rgb_np.shape[2] < 3:
        return None
    rgb = rgb_np[..., :3]
    border = np.concatenate([rgb[0], rgb[-1], rgb[:, 0], rgb[:, -1]], axis=0).astype(np.float32)
    bg_col = np.median(border, axis=0)
    border_std = float(np.std(border, axis=0).max())
    if border_std >= 14.0:
        return None

    tol = max(8.0, min(16.0, border_std * 4.0 + 6.0))
    diff = np.linalg.norm(rgb.astype(np.float32) - bg_col[None, None, :], axis=-1)
    is_bg_cand = (diff < tol).astype(np.uint8)
    _, labels = cv2.connectedComponents(is_bg_cand, connectivity=4)
    border_labels = set(
        np.unique(np.concatenate([labels[0], labels[-1], labels[:, 0], labels[:, -1]]))
    ) - {0}
    if not border_labels:
        return None

    fg = (~np.isin(labels, list(border_labels))).astype(np.uint8) * 255
    contours, _ = cv2.findContours(fg, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    fg_filled = np.zeros_like(fg)
    if contours:
        cv2.drawContours(fg_filled, contours, -1, 255, thickness=cv2.FILLED)
    else:
        return None

    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    fg_eroded = cv2.erode(fg_filled, kernel, iterations=1)
    fg_soft = cv2.GaussianBlur(fg_eroded, (3, 3), 0)

    fg_frac = float((fg_soft > 127).mean())
    border_fg_frac = float(
        np.concatenate([fg_soft[0], fg_soft[-1], fg_soft[:, 0], fg_soft[:, -1]]).mean() / 255.0
    )
    if fg_frac < 0.02 or fg_frac > 0.90 or border_fg_frac >= 0.25:
        return None
    return fg_soft


def _preprocess_image_rgba(
    image: Image.Image,
    size: int = 518,
    auto_remove_bg: bool = True,
    fill_ratio: float = 0.8,
) -> np.ndarray:
    """EXIF-corrects, removes background (via TPM-MLX's rembg), centers, and resizes to straight RGBA [0, 1]."""
    img = ImageOps.exif_transpose(image)
    has_alpha = False
    if img.mode == "RGBA":
        a_ch = np.asarray(img)[..., 3]
        transparent_frac = float((a_ch < 32).mean())
        border_a = np.concatenate([a_ch[0], a_ch[-1], a_ch[:, 0], a_ch[:, -1]])
        has_alpha = transparent_frac >= 0.01 or float((border_a < 128).mean()) >= 0.25

    if auto_remove_bg and not has_alpha:
        from rembg import remove

        orig_rgb_pil = img.convert("RGB")
        orig_rgb = np.asarray(orig_rgb_pil, dtype=np.uint8)
        rgba_pil = remove(orig_rgb_pil).convert("RGBA")
        arr_rm = np.asarray(rgba_pil, dtype=np.uint8)
        a_rm = arr_rm[..., 3]
        border_alpha = np.concatenate([a_rm[0], a_rm[-1], a_rm[:, 0], a_rm[:, -1]]).astype(np.float32) / 255.0
        border_alpha_mean = float(border_alpha.mean())
        fg_frac = float((a_rm > 20).mean())
        if border_alpha_mean > 0.65 or fg_frac > 0.92 or fg_frac < 0.01:
            fb_alpha = _segment_uniform_border_bg(orig_rgb)
            if fb_alpha is not None:
                logger.info(
                    "FLiTo preprocess: rembg left solid backdrop (border_alpha=%.2f, fg_frac=%.2f); "
                    "applied uniform-border flood-fill fallback.",
                    border_alpha_mean,
                    fg_frac,
                )
                out_rgba = np.concatenate([orig_rgb, fb_alpha[..., None]], axis=-1)
                rgba_pil = Image.fromarray(out_rgba, mode="RGBA")
    else:
        rgba_pil = img.convert("RGBA")

    arr = np.asarray(rgba_pil, dtype=np.uint8)
    alpha = arr[..., 3]
    ys, xs = np.where(alpha > 20)
    if xs.size > 0 and ys.size > 0:
        x0, x1 = int(xs.min()), int(xs.max()) + 1
        y0, y1 = int(ys.min()), int(ys.max()) + 1
        crop = rgba_pil.crop((x0, y0, x1, y1))
        cw, ch = crop.size
        side = int(round(max(cw, ch) / max(0.3, min(1.0, fill_ratio))))
        canvas = Image.new("RGBA", (side, side), (0, 0, 0, 0))
        canvas.paste(crop, ((side - cw) // 2, (side - ch) // 2))
        rgba_pil = canvas
    else:
        # Fallback: square-pad full image
        w, h = rgba_pil.size
        side = max(w, h)
        canvas = Image.new("RGBA", (side, side), (255, 255, 255, 255))
        canvas.paste(rgba_pil, ((side - w) // 2, (side - h) // 2))
        rgba_pil = canvas

    rgba_resized = rgba_pil.resize((size, size), Image.Resampling.LANCZOS)
    return (np.asarray(rgba_resized, dtype=np.float32) / 255.0).clip(0.0, 1.0)


# ---------------------------------------------------------------------------
# Unified FLiToPipeline
# ---------------------------------------------------------------------------

class FLiToPipeline:
    """Native Apple Silicon MLX pipeline for Apple FLiTo (1-step / 4-step Image-to-3D)."""

    def __init__(
        self,
        model_id: str,
        dino: MLXSpatialDinov2,
        dit: MultiHeadFullSelfDiffusionTransformer,
        gs_decoder: MLXGaussianDecoderXv,
        voxel_decoder: SSLatentDecoder,
        ss_decoder: SparseStructureDecoder,
        mesh_decoder: Optional[FLiToMeshDecoder],
        *,
        latent_mean: float = 0.0661,
        latent_std: float = 1.6464,
        t_eps: float = 0.0,
        num_latent: int = 8192,
        dim_latent: int = 32,
        cond_size: int = 518,
        default_steps: int = 1,
        compute_dtype: mx.Dtype = mx.float16,
    ):
        self.model_id = model_id
        self.dino = dino
        self.dit = dit
        self.gs_decoder = gs_decoder
        self.voxel_decoder = voxel_decoder
        self.ss_decoder = ss_decoder
        self.mesh_decoder = mesh_decoder
        self.latent_mean = float(latent_mean)
        self.latent_std = float(latent_std)
        self.t_eps = float(t_eps)
        self.num_latent = int(num_latent)
        self.dim_latent = int(dim_latent)
        self.cond_size = int(cond_size)
        self.default_steps = int(default_steps)
        self.compute_dtype = compute_dtype

    @classmethod
    def from_pretrained(
        cls,
        model_id: str = "apple/FLiTo",
        dtype: mx.Dtype = mx.float16,
        load_sdf_mesh: bool = True,
    ) -> "FLiToPipeline":
        t0 = time.perf_counter()
        ckpt_path, default_steps = _resolve_flito_checkpoint(model_id)
        logger.info(f"Loading FLiTo checkpoint '{ckpt_path.name}' (default_steps={default_steps})...")

        ckpt = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
        hp = ckpt.get("hyper_parameters", {})
        sd = ckpt["state_dict"]

        cond_size = int(hp.get("cond_height_px", 518))
        latent_mean = float(hp.get("latent_mean", 0.0661))
        latent_std = float(hp.get("latent_std", 1.6464))
        t_eps = float(hp.get("t_eps", 0.0))
        num_latent = int(hp.get("num_latent", 8192))

        dino = _build_mlx_spatial_dino(sd, cond_height=cond_size, cond_width=cond_size)
        dit = _build_mlx_dit_imf(sd, hp, compute_dtype=dtype)
        gs_decoder = _build_mlx_gs_decoder(sd, compute_dtype=mx.bfloat16)

        # Prefer fine-tuned mesh-occupancy voxel decoder (lito_new_ft_voxel.ckpt) if cached
        voxel_decoder = SSLatentDecoder()
        vox_ckpt_path = _resolve_optional_voxel_ckpt()
        if vox_ckpt_path is not None:
            logger.info(f"Loading fine-tuned voxel decoder from '{vox_ckpt_path.name}'...")
            vsd = torch.load(str(vox_ckpt_path), map_location="cpu", weights_only=False)["state_dict"]
            vsub = {k[len("voxel_decoder."):]: v.float() for k, v in vsd.items() if k.startswith("voxel_decoder.")}
            voxel_decoder.load_state_dict(vsub, strict=True)
            del vsd, vsub
        else:
            vsub = {
                k[len("pretrained_tokenizer.voxel_decoder."):]: v.float()
                for k, v in sd.items()
                if k.startswith("pretrained_tokenizer.voxel_decoder.")
            }
            voxel_decoder.load_state_dict(vsub, strict=True)
            del vsub
        voxel_decoder.eval()

        # Load TRELLIS 16^3 -> 64^3 SparseStructureDecoder
        from safetensors import safe_open

        ss_path = _resolve_ss_decoder_weights()
        ss_decoder = SparseStructureDecoder()
        ss_sd: Dict[str, torch.Tensor] = {}
        with safe_open(str(ss_path), framework="pt", device="cpu") as f:
            for k in f.keys():
                ss_sd[k] = f.get_tensor(k).float()
        ss_decoder.load_state_dict(ss_sd, strict=True)
        ss_decoder.eval()
        del ss_sd

        # Optional SDF mesh decoder (MLX perceiver + CPU sparse subdivide + FlexiCubes)
        mesh_decoder = None
        if load_sdf_mesh and any(k.startswith("pretrained_tokenizer.mesh_decoder.") for k in sd):
            logger.info("Loading LiTo FlexiCubes SDF mesh decoder (MLX perceiver + cropped FlexiCubes)...")
            mesh_decoder = FLiToMeshDecoder.from_state_dict(sd, compute_dtype=mx.bfloat16)

        # Free raw 4.1 GB PyTorch checkpoint immediately
        del sd, ckpt
        gc.collect()
        reclaim_metal_memory()

        logger.info(
            f"FLiToPipeline ready in {time.perf_counter() - t0:.2f}s "
            f"(Active Metal: {get_active_memory_gb():.2f} GB)."
        )
        return cls(
            model_id=model_id,
            dino=dino,
            dit=dit,
            gs_decoder=gs_decoder,
            voxel_decoder=voxel_decoder,
            ss_decoder=ss_decoder,
            mesh_decoder=mesh_decoder,
            latent_mean=latent_mean,
            latent_std=latent_std,
            t_eps=t_eps,
            num_latent=num_latent,
            dim_latent=int(dit.dim_latent_in // max(1, dit.patch_size)),
            cond_size=cond_size,
            default_steps=default_steps,
            compute_dtype=dtype,
        )

    def unload(self) -> None:
        self.dino = None
        self.dit = None
        self.gs_decoder = None
        self.voxel_decoder = None
        self.ss_decoder = None
        self.mesh_decoder = None
        gc.collect()
        reclaim_metal_memory()

    def generate(
        self,
        image: Image.Image,
        *,
        steps: Optional[int] = None,
        seed: Optional[int] = None,
        auto_remove_bg: bool = True,
        decode_sdf_mesh: bool = True,
        output_base_path: Optional[Union[str, Path]] = None,
        export_formats: Optional[List[str]] = None,
    ) -> Dict[str, Any]:
        """Runs full Apple FLiTo Image-to-3D inference on Apple Silicon MLX."""
        timings: Dict[str, float] = {}
        eff_steps = int(steps) if steps is not None else self.default_steps
        eff_seed = int(seed) if seed is not None else int(time.time()) % (2**31 - 1)
        mx.random.seed(eff_seed)

        # 1. Preprocess input image -> (1, 518, 518, 4) straight RGBA [0, 1]
        t0 = time.perf_counter()
        rgba_np = _preprocess_image_rgba(image, size=self.cond_size, auto_remove_bg=auto_remove_bg)
        timings["preprocess_s"] = time.perf_counter() - t0

        # 2. MLX DINOv2 + learnable RGBA conditioning
        t0 = time.perf_counter()
        rgb_mx = mx.array(rgba_np[..., :3][None, ...])  # (1, H, W, 3)
        alpha_mx = mx.array(rgba_np[..., 3:4][None, ...])  # (1, H, W, 1)
        # Straight RGB -> premultiplied NCHW for MLXSpatialDinov2
        premult_nchw = mx.transpose(rgb_mx * alpha_mx, axes=(0, 3, 1, 2))
        alpha_nchw = mx.transpose(alpha_mx, axes=(0, 3, 1, 2))
        dino_out = self.dino(
            premultiplied_rgb=premult_nchw,
            alpha=alpha_nchw,
        )
        cond_tokens = dino_out["out_tokens"] if isinstance(dino_out, dict) else dino_out
        if cond_tokens.ndim == 4:
            # Flatten view dim if present
            b_c, q_c, m_c, d_c = cond_tokens.shape
            cond_tokens = cond_tokens.reshape(b_c, q_c * m_c, d_c)
        cond_tokens = cond_tokens.astype(self.compute_dtype)
        mx.eval(cond_tokens)
        timings["dino_s"] = time.perf_counter() - t0

        # 3. MLX iMeanFlow 1-step (or N-step) Euler DiT sampling
        t0 = time.perf_counter()
        x = mx.random.normal(shape=(1, self.num_latent, self.dim_latent), dtype=mx.float32)
        ts = mx.linspace(self.t_eps, 1.0, eff_steps + 1)
        mx.eval(ts)
        cfg_1 = mx.full((1,), 1.0)
        cfg_0 = mx.full((1,), 0.0)
        for i in range(eff_steps):
            t_start = mx.broadcast_to(ts[i], (1,))
            t_end = mx.broadcast_to(ts[i + 1], (1,))
            outs = self.dit(
                tokens=x.astype(self.compute_dtype),
                t_start=t_start,
                t_end=t_end,
                cfg_scale=cfg_1,
                cfg_start_time=cfg_0,
                cfg_end_time=cfg_1,
                cond=cond_tokens,
                cond_drop_mask=None,
                modality_idxs=[0],
            )
            u = outs[0].astype(mx.float32)
            h_step = (t_end - t_start).astype(mx.float32).reshape(1, 1, 1)
            x = x + h_step * u
            mx.eval(x)

        latent_unnorm = x * self.latent_std + self.latent_mean
        mx.eval(latent_unnorm)
        timings["dit_sample_s"] = time.perf_counter() - t0

        # 4. Voxel Occupancy Decode (64^3) on CPU/PyTorch
        t0 = time.perf_counter()
        with torch.no_grad():
            lat_t = torch.from_numpy(np.array(latent_unnorm.astype(mx.float32)))
            ss_lat = self.voxel_decoder(lat_t)
            occ_logits = self.ss_decoder(ss_lat)
            occ_prob = torch.sigmoid(occ_logits)[0, 0].cpu().numpy()
        occ_ijk, init_coord_np = occ_grid_to_coords(occ_prob, threshold=0.5, grid_size=64)
        if occ_ijk.shape[0] == 0:
            raise RuntimeError("FLiTo predicted an empty 64^3 occupancy grid.")
        timings["voxel_decode_s"] = time.perf_counter() - t0

        # 5. MLX 3D Gaussian Decoder
        t0 = time.perf_counter()
        n_cells = int(occ_ijk.shape[0])
        voxel_infos = build_voxel_infos_for_mlx(
            init_coord_np, cell_width=0.25, num_blocks=6, num_self_attn=2
        )
        shape_out_mx, color_out_mx = self.gs_decoder(
            latent=latent_unnorm.reshape(-1, self.dim_latent).astype(mx.bfloat16),
            init_query_coord=mx.array(init_coord_np).astype(mx.bfloat16),
            q_seq_lens=[n_cells],
            kv_seq_lens=[self.num_latent],
            voxel_infos_per_block=voxel_infos,
        )
        mx.eval(shape_out_mx, color_out_mx)
        gs_dict = _decode_raw_gaussians(
            shape_out=np.array(shape_out_mx.astype(mx.float32)),
            color_out=np.array(color_out_mx.astype(mx.float32)),
            init_coord=init_coord_np,
        )
        gaussian_count = int(gs_dict["xyz_w"].shape[0])
        timings["gs_decode_s"] = time.perf_counter() - t0

        # 6. Export .ply and .spz Gaussian Splats
        fmts = [f.lower() for f in (export_formats or ["glb", "ply", "spz"])]
        ply_path: Optional[Path] = None
        spz_path: Optional[Path] = None
        if output_base_path is not None:
            t0 = time.perf_counter()
            base_p = Path(output_base_path)
            if "ply" in fmts:
                ply_path = save_gaussians_ply(gs_dict, base_p.with_suffix(".ply"))
            if "spz" in fmts:
                spz_path = save_gaussians_spz(gs_dict, base_p.with_suffix(".spz"))
            timings["splat_export_s"] = time.perf_counter() - t0

        # 7. Optional FlexiCubes SDF Mesh colored from Gaussians
        mesh = None
        want_mesh = decode_sdf_mesh and any(f in fmts for f in ("glb", "usdz", "obj"))
        if want_mesh and self.mesh_decoder is not None:
            t0 = time.perf_counter()
            mesh = self.mesh_decoder.decode_to_trimesh(
                latent_mx=latent_unnorm,
                occ_ijk=occ_ijk,
                gs_dict=gs_dict,
                compute_dtype=mx.bfloat16,
            )
            timings["sdf_mesh_s"] = time.perf_counter() - t0

        return {
            "mesh": mesh,
            "gs_dict": gs_dict,
            "gaussian_count": gaussian_count,
            "occupied_cells": n_cells,
            "ply_path": ply_path,
            "spz_path": spz_path,
            "timing_breakdown": timings,
            "steps_used": eff_steps,
        }
