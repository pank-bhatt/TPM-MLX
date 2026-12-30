# Copyright (C) 2026 Apple Inc. All Rights Reserved.
# Adapted for TPM-MLX native Apple Silicon inference (no PyTorch3D / spconv).

"""FLiTo FlexiCubes SDF mesh decoder: MLX perceiver + PyTorch sparse subdivide + cropped FlexiCubes."""

from __future__ import annotations

import functools
import logging
from typing import Any, Dict, List, Optional, Tuple

import mlx.core as mx
from mlx import nn as mx_nn
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import trimesh

from tpm_mlx.diffusion_3d.flito.flexicubes import FlexiCubes
from tpm_mlx.diffusion_3d.flito.gaussian_decoder import (
    MLXOutputMLP,
    MLXSPointPerceiverEncoder,
    MLXSPointPerceiverEncoderBlock,
)
from tpm_mlx.diffusion_3d.flito.layers import FourierEmbed
from tpm_mlx.diffusion_3d.flito.voxel_decoder import build_voxel_infos_for_mlx

logger = logging.getLogger(__name__)

# Corner offsets for FlexiCubes / TRELLIS (8, 3)
_CUBE_CORNERS = torch.tensor(
    [[0, 0, 0], [1, 0, 0], [0, 1, 0], [1, 1, 0], [0, 0, 1], [1, 0, 1], [0, 1, 1], [1, 1, 1]],
    dtype=torch.int32,
)
_CHILD_OFFSETS = torch.nonzero(torch.ones(2, 2, 2, dtype=torch.int32)).int()

# SH degree 0 constant: 1 / (2 * sqrt(pi))
_SH_C0 = 0.28209479177387814


def _sh2rgb(sh_dc: np.ndarray) -> np.ndarray:
    return sh_dc * _SH_C0 + 0.5


def bake_vertex_colors_from_gaussians(
    vertices_lito: np.ndarray,
    gs_dict: Dict[str, np.ndarray],
    num_neighbors: int = 8,
) -> np.ndarray:
    """Computes vertex RGB colors [0, 1] as opacity/distance-weighted mean of nearest Gaussians."""
    from scipy.spatial import cKDTree

    gs_xyz = np.asarray(gs_dict["xyz_w"], dtype=np.float32).reshape(-1, 3)
    n = gs_xyz.shape[0]
    if n == 0:
        return np.full((len(vertices_lito), 3), 0.72, dtype=np.float32)

    rgb_sh = np.asarray(gs_dict["rgb_sh"], dtype=np.float32).reshape(n, -1, 3)
    gs_rgb = rgb_sh[:, 0] if rgb_sh.shape[1] == 1 else _sh2rgb(rgb_sh[:, 0])
    gs_rgb = np.clip(gs_rgb, 0.0, 1.0).astype(np.float32)
    gs_opac = np.asarray(gs_dict["opacity"], dtype=np.float32).reshape(n)

    k = min(int(num_neighbors), n)
    dist, idx = cKDTree(gs_xyz).query(np.asarray(vertices_lito, dtype=np.float64), k=k, workers=-1)
    if k == 1:
        dist = dist[:, None]
        idx = idx[:, None]
    weight = gs_opac[idx] / (dist + 1e-3)
    rgb = (weight[..., None] * gs_rgb[idx]).sum(axis=1)
    out = rgb / np.maximum(weight.sum(axis=1, keepdims=True), 1e-8)
    return np.clip(out, 0.0, 1.0).astype(np.float32)


def _lito_to_yup(vertices: np.ndarray) -> np.ndarray:
    """Rotates LiTo Z-up coordinates to glTF/Three.js Y-up via Rx(-90 deg): (x, y, z) -> (x, z, -y)."""
    v = np.asarray(vertices, dtype=np.float32)
    out = np.empty_like(v)
    out[:, 0] = v[:, 0]
    out[:, 1] = v[:, 2]
    out[:, 2] = -v[:, 1]
    return out


# ---------------------------------------------------------------------------
# Sparse Subdivide Head (PyTorch CPU — matches sparse_mesh_head.py exactly)
# ---------------------------------------------------------------------------

class _LiteSparseTensor:
    def __init__(self, feats: torch.Tensor, coords: torch.Tensor):
        self.feats = feats
        self.coords = coords

    @property
    def shape(self) -> torch.Size:
        b = int(self.coords[:, 0].max()) + 1 if len(self.coords) else 0
        return torch.Size([b, self.feats.shape[1]])

    def replace(self, feats: torch.Tensor) -> "_LiteSparseTensor":
        return _LiteSparseTensor(feats=feats, coords=self.coords)


def _subdivide(x: _LiteSparseTensor) -> _LiteSparseTensor:
    offsets = torch.cat([torch.zeros(8, 1, dtype=torch.int32), _CHILD_OFFSETS], dim=1).to(x.coords)
    coords = x.coords.clone()
    coords[:, 1:] *= 2
    coords = (coords[:, None] + offsets[None]).reshape(-1, 4)
    feats = x.feats[:, None].expand(-1, 8, -1).reshape(-1, x.feats.shape[1])
    return _LiteSparseTensor(feats=feats, coords=coords)


def _group_norm32(norm: nn.GroupNorm, x: _LiteSparseTensor) -> _LiteSparseTensor:
    f = x.feats.float().t().unsqueeze(0)  # (1, c, n)
    out = F.group_norm(f, norm.num_groups, norm.weight.float(), norm.bias.float(), norm.eps)[0].t()
    return x.replace(out.to(x.feats.dtype))


def _subm_conv3d_ref(
    feats: torch.Tensor,
    coords: torch.Tensor,
    weight: torch.Tensor,
    bias: Optional[torch.Tensor],
) -> torch.Tensor:
    co, k = weight.shape[0], weight.shape[1]
    r = k // 2
    c = coords.long()
    span = int(c[:, 1:].max()) + 2 * r + 2
    shift = c[:, 1:] + r + 1
    keys = ((c[:, 0] * span + shift[:, 0]) * span + shift[:, 1]) * span + shift[:, 2]
    order = torch.argsort(keys)
    sorted_keys = keys[order]
    n = len(feats)
    out = torch.zeros(n, co, dtype=feats.dtype, device=feats.device)
    for kx in range(k):
        for ky in range(k):
            for kz in range(k):
                q_xyz = shift + torch.tensor([kx - r, ky - r, kz - r], device=c.device)
                query = ((c[:, 0] * span + q_xyz[:, 0]) * span + q_xyz[:, 1]) * span + q_xyz[:, 2]
                pos = torch.clamp(torch.searchsorted(sorted_keys, query), max=n - 1)
                found = sorted_keys[pos] == query
                if found.any():
                    out[found] += feats[order[pos[found]]] @ weight[:, kx, ky, kz, :].t()
    return out if bias is None else out + bias


class _ConvParams(nn.Module):
    def __init__(self, ci: int, co: int, k: int):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(co, k, k, k, ci))
        self.bias = nn.Parameter(torch.empty(co))


class _SubMConv3d(nn.Module):
    def __init__(self, ci: int, co: int, k: int):
        super().__init__()
        self.conv = _ConvParams(ci, co, k)

    def forward(self, x: _LiteSparseTensor) -> _LiteSparseTensor:
        w, b = self.conv.weight, self.conv.bias
        if w.shape[1] == 1:
            return x.replace(x.feats @ w.reshape(w.shape[-1], w.shape[0]) + b)
        return x.replace(_subm_conv3d_ref(x.feats, x.coords, w, b))


class _SubdivideBlock3d(nn.Module):
    def __init__(self, channels: int, out_channels: int, num_groups: int = 32):
        super().__init__()
        self.act_layers = nn.Sequential(nn.GroupNorm(num_groups, channels, eps=1e-5), nn.SiLU())
        self.out_layers = nn.Sequential(
            _SubMConv3d(channels, out_channels, 3),
            nn.GroupNorm(num_groups, out_channels, eps=1e-5),
            nn.SiLU(),
            _SubMConv3d(out_channels, out_channels, 3),
        )
        self.skip_connection = (
            nn.Identity() if out_channels == channels else _SubMConv3d(channels, out_channels, 1)
        )

    def forward(self, x: _LiteSparseTensor) -> _LiteSparseTensor:
        h = _group_norm32(self.act_layers[0], x)
        h = _subdivide(h.replace(F.silu(h.feats)))
        x = _subdivide(x)
        h = self.out_layers[0](h)
        h = _group_norm32(self.out_layers[1], h)
        h = self.out_layers[3](h.replace(F.silu(h.feats)))
        if isinstance(self.skip_connection, nn.Identity):
            return h.replace(h.feats + x.feats)
        return h.replace(h.feats + self.skip_connection(x).feats)


# ---------------------------------------------------------------------------
# Cropped FlexiCubes Extraction (zero 4.7 GB dense grid allocation)
# ---------------------------------------------------------------------------

def _unique_rows_1d(
    rows: torch.Tensor,
    return_counts: bool = False,
) -> Tuple[torch.Tensor, ...]:
    m, c = rows.shape
    base = int(rows.max()) + 1 if m > 0 else 1
    assert base**c < 2**63, f"rows too large for one int64 key: base {base}, {c} columns"
    r = rows.long()
    key = r[:, 0]
    for j in range(1, c):
        key = key * base + r[:, j]
    out = torch.unique(key, sorted=True, return_inverse=True, return_counts=return_counts)
    rest = out[0]
    digits = []
    for _ in range(c):
        digits.append(rest % base)
        rest = rest // base
    unique = torch.stack(digits[::-1], dim=1).to(rows.dtype)
    return (unique,) + tuple(out[1:])


class _FlexiCubesUniqueRows(FlexiCubes):
    """FlexiCubes using 1D int64-key unique in `_identify_surf_edges` for fast CPU extraction."""

    @torch.no_grad()
    def _identify_surf_edges(self, s_n, cube_fx8, surf_cubes):
        occ_n = s_n < 0
        all_edges = cube_fx8[surf_cubes][:, self.cube_edges].reshape(-1, 2)
        unique_edges, _idx_map, counts = _unique_rows_1d(all_edges, return_counts=True)

        unique_edges = unique_edges.long()
        mask_edges = occ_n[unique_edges.reshape(-1)].reshape(-1, 2).sum(-1) == 1

        surf_edges_mask = mask_edges[_idx_map]
        counts = counts[_idx_map]

        mapping = torch.ones((unique_edges.shape[0]), dtype=torch.long, device=cube_fx8.device) * -1
        mapping[mask_edges] = torch.arange(mask_edges.sum(), device=cube_fx8.device)
        idx_map = mapping[_idx_map]
        surf_edges = unique_edges[mask_edges]
        return surf_edges, idx_map, counts, surf_edges_mask


@functools.lru_cache(maxsize=None)
def _flexicubes_unique_rows(device: str = "cpu") -> _FlexiCubesUniqueRows:
    return _FlexiCubesUniqueRows(device=device)


def _extract_flexicubes_cropped(
    coords_ijk: torch.Tensor,
    feats: torch.Tensor,
    res: int = 256,
    full_width: float = 2.0,
    margin: int = 2,
) -> Tuple[np.ndarray, np.ndarray]:
    """Extracts a triangle mesh from 256^3 sparse FlexiCubes features strictly inside the active bounding box."""
    sdf_bias = -1.0 / float(res)
    # Channel layout (101 total): sdf(8), deform(24), weights(21), color(48)
    sdf = feats[:, :8].reshape(-1, 8, 1) + sdf_bias
    deform = feats[:, 8:32].reshape(-1, 8, 3)
    weights = feats[:, 32:53].reshape(-1, 21)

    v_attrs_corner = torch.cat([sdf, deform], dim=-1)  # (n, 8, 4)
    verts = (_CUBE_CORNERS.unsqueeze(0) + coords_ijk.unsqueeze(1)).reshape(-1, 3)
    v_pos, inv = _unique_rows_1d(verts)
    cubes = inv.reshape(-1, 8)
    nv = v_pos.shape[0]
    reduced = torch.zeros(nv, 4, dtype=torch.float32)
    v_attrs_avg = torch.scatter_reduce(
        reduced,
        0,
        cubes.unsqueeze(-1).expand(-1, -1, 4).flatten(0, 1),
        v_attrs_corner.flatten(0, 1).float(),
        reduce="mean",
        include_self=False,
    )

    lo = (coords_ijk.min(dim=0).values.long() - margin).clamp(min=0)
    hi = (coords_ijk.max(dim=0).values.long() + margin).clamp(max=res - 1)
    cube_shape = (hi - lo + 1).tolist()
    vert_shape = [s + 1 for s in cube_shape]

    v_attrs_d = torch.zeros(vert_shape + [4], dtype=torch.float32)
    v_attrs_d[..., 0] = 1.0  # outside SDF default
    vl = v_pos.long() - lo
    v_attrs_d[vl[:, 0], vl[:, 1], vl[:, 2], :] = v_attrs_avg
    v_attrs_d = v_attrs_d.reshape(-1, 4)

    weights_d = torch.zeros(cube_shape + [21], dtype=torch.float32)
    cl = coords_ijk.long() - lo
    weights_d[cl[:, 0], cl[:, 1], cl[:, 2], :] = weights.float()
    weights_d = weights_d.reshape(-1, 21)

    axes = [torch.arange(s, dtype=torch.long) for s in vert_shape]
    grid = torch.stack(torch.meshgrid(*axes, indexing="ij"), dim=-1).reshape(-1, 3) + lo
    x_nx3 = (grid.float() / float(res) - 0.5 + (1.0 - 1e-8) / float(res * 2) * torch.tanh(v_attrs_d[:, 1:4])) * full_width

    vid = torch.arange(vert_shape[0] * vert_shape[1] * vert_shape[2], dtype=torch.long).reshape(vert_shape)
    base = vid[: cube_shape[0], : cube_shape[1], : cube_shape[2]].reshape(-1)
    corner_offset = (_CUBE_CORNERS[:, 0].long() * vert_shape[1] + _CUBE_CORNERS[:, 1].long()) * vert_shape[2] + _CUBE_CORNERS[:, 2].long()
    cube_idx = base[:, None] + corner_offset[None]

    fc = _flexicubes_unique_rows("cpu")
    vertices, faces, _ = fc(
        x_nx3=x_nx3,
        s_n=v_attrs_d[:, 0],
        cube_fx8=cube_idx,
        res=cube_shape,
        beta_fx12=weights_d[:, :12],
        alpha_fx8=weights_d[:, 12:20],
        gamma_f=weights_d[:, 20],
        training=False,
    )
    return vertices.detach().cpu().numpy().astype(np.float32), faces.detach().cpu().numpy().astype(np.int64)


# ---------------------------------------------------------------------------
# Unified MLX Perceiver + PyTorch Sparse MeshDecoderV2 Wrapper
# ---------------------------------------------------------------------------

class FLiToMeshDecoder:
    """Runs LiTo's `MeshDecoder_v2`: perceiver on Metal MLX, sparse subdivide + FlexiCubes on CPU."""

    def __init__(
        self,
        xyz_encoding: FourierEmbed,
        point_linear: mx_nn.Linear,
        point_mlp: MLXOutputMLP,
        perceiver: MLXSPointPerceiverEncoder,
        upsample: nn.ModuleList,
        out_layer: nn.Linear,
        grid_size: int = 64,
    ):
        self.xyz_encoding = xyz_encoding
        self.point_linear = point_linear
        self.point_mlp = point_mlp
        self.perceiver = perceiver
        self.upsample = upsample
        self.out_layer = out_layer
        self.grid_size = grid_size

    @classmethod
    def from_state_dict(
        cls,
        state_dict: Dict[str, torch.Tensor],
        prefix: str = "pretrained_tokenizer.mesh_decoder.",
        compute_dtype: mx.Dtype = mx.bfloat16,
    ) -> "FLiToMeshDecoder":
        """Builds `FLiToMeshDecoder` directly from checkpoint tensors (zero intermediate torch perceiver)."""
        sub = {k[len(prefix):]: v for k, v in state_dict.items() if k.startswith(prefix)}
        if not sub:
            raise ValueError(f"No mesh decoder tensors found under prefix '{prefix}'.")

        xyz_enc = FourierEmbed(
            dim_pos=3,
            include_input=True,
            min_freq_log2=0.0,
            max_freq_log2=12.0,
            num_freqs=32,
            log_sampling=True,
        )
        point_linear = mx_nn.Linear(xyz_enc.dim_out, 512)
        point_mlp = MLXOutputMLP(
            num_layers=1,
            dim_in=512,
            dim_hidden=512,
            dim_out=512,
            mlp_type="swiglu",
            mlp_add_bias=True,
            contract=False,
        )
        blocks = [
            MLXSPointPerceiverEncoderBlock(
                dim_latent=512,
                dim_token=32,
                dim_qkv=512,
                cross_attn_type="global",
                self_attn_type="localized_voxel",
                num_self_attn=2,
                num_self_heads=16,
                num_cross_heads=16,
                use_rmsnorm=True,
                mlp_ratio=4.0,
                mlp_type="swiglu",
                linear_in_attn_add_bias=True,
                mlp_add_bias=True,
                add_kv_linear=True,
            )
            for _ in range(6)
        ]
        perceiver = MLXSPointPerceiverEncoder(blocks=blocks)

        def _t2mx(t: torch.Tensor) -> mx.array:
            return mx.array(t.detach().cpu().float().numpy())

        def _load_mlx_module(mod: mx_nn.Module, mod_prefix: str, seq_map: bool = False) -> None:
            pairs: List[Tuple[str, mx.array]] = []
            for k, v in sub.items():
                if not k.startswith(mod_prefix):
                    continue
                rk = k[len(mod_prefix):]
                if seq_map:
                    if rk.startswith("0."):
                        rk = "norms.0." + rk[2:]
                    elif rk.startswith("1."):
                        rk = "mlps.0." + rk[2:]
                    elif rk.startswith("2."):
                        rk = "final_layer." + rk[2:]
                if ".w12." in rk:
                    half = v.shape[0] // 2
                    pairs.append((rk.replace(".w12.", ".w1."), _t2mx(v[:half])))
                    pairs.append((rk.replace(".w12.", ".w2."), _t2mx(v[half:])))
                else:
                    pairs.append((rk, _t2mx(v)))
            mod.load_weights(pairs)

        _load_mlx_module(point_linear, "point_linear.")
        _load_mlx_module(point_mlp, "point_mlp.", seq_map=True)
        _load_mlx_module(perceiver, "perceiver.")

        # Cast MLX perceiver weights to compute_dtype on Metal for speed & low memory
        import mlx.utils as mlx_utils

        for m in (point_linear, point_mlp, perceiver):
            m.update(mlx_utils.tree_map(lambda x: x.astype(compute_dtype) if isinstance(x, mx.array) else x, m.parameters()))
            mx.eval(m.parameters())

        # Sparse subdivide head on CPU PyTorch (float32)
        upsample = nn.ModuleList([
            _SubdivideBlock3d(512, 128),
            _SubdivideBlock3d(128, 64),
        ])
        out_layer = nn.Linear(64, 101)
        up_sd = {k[len("upsample."):]: v.float() for k, v in sub.items() if k.startswith("upsample.")}
        out_sd = {k[len("out_layer."):]: v.float() for k, v in sub.items() if k.startswith("out_layer.")}
        upsample.load_state_dict(up_sd, strict=True)
        out_layer.load_state_dict(out_sd, strict=True)
        upsample.eval()
        out_layer.eval()

        return cls(
            xyz_encoding=xyz_enc,
            point_linear=point_linear,
            point_mlp=point_mlp,
            perceiver=perceiver,
            upsample=upsample,
            out_layer=out_layer,
            grid_size=64,
        )

    @torch.no_grad()
    def decode_to_trimesh(
        self,
        latent_mx: mx.array,
        occ_ijk: np.ndarray,
        gs_dict: Optional[Dict[str, np.ndarray]] = None,
        compute_dtype: mx.Dtype = mx.bfloat16,
    ) -> trimesh.Trimesh:
        """Decodes LiTo tokens + occupied 64^3 voxels into a vertex-colored Y-up `trimesh.Trimesh`."""
        n = int(occ_ijk.shape[0])
        if n == 0:
            raise RuntimeError("FLiTo voxel occupancy grid is empty; cannot extract SDF mesh.")

        cw = 2.0 / float(self.grid_size)
        occ_xyz_np = (occ_ijk.astype(np.float32) + 0.5) * cw - 1.0
        voxel_infos = build_voxel_infos_for_mlx(
            occ_xyz_np, cell_width=cw * 8.0, num_blocks=6, num_self_attn=2
        )

        coord_mx = mx.array(occ_xyz_np)
        pe = self.xyz_encoding(coord_mx).astype(compute_dtype)
        q = self.point_linear(pe)
        q = self.point_mlp(q)
        kv = latent_mx.reshape(-1, latent_mx.shape[-1]).astype(compute_dtype)

        q_out = self.perceiver(
            input_tokens=kv,
            latent_tokens=q,
            q_seq_lens=[n],
            kv_seq_lens=[int(kv.shape[0])],
            voxel_infos_per_block=voxel_infos,
        )
        mx.eval(q_out)
        q_torch = torch.from_numpy(np.array(q_out.astype(mx.float32)))

        # Build (n, 4) [b, i, j, k]
        ijk_t = torch.from_numpy(occ_ijk.astype(np.int32))
        b_col = torch.zeros((n, 1), dtype=torch.int32)
        h_sp = _LiteSparseTensor(feats=q_torch, coords=torch.cat([b_col, ijk_t], dim=1))
        for blk in self.upsample:
            h_sp = blk(h_sp)
        feats_101 = self.out_layer(h_sp.feats)
        coords_256 = h_sp.coords[:, 1:]

        verts_lito, faces = _extract_flexicubes_cropped(coords_256, feats_101, res=256, full_width=2.0)
        if len(verts_lito) == 0 or len(faces) == 0:
            raise RuntimeError("FlexiCubes extracted an empty mesh.")

        vertex_colors = None
        if gs_dict is not None:
            rgb = bake_vertex_colors_from_gaussians(verts_lito, gs_dict, num_neighbors=8)
            alpha = np.ones((len(rgb), 1), dtype=np.float32)
            vertex_colors = np.clip(np.round(np.concatenate([rgb, alpha], axis=1) * 255.0), 0, 255).astype(np.uint8)

        # Rotate LiTo Z-up -> glTF/Three.js Y-up so <model-viewer> & SparkJS align identically
        verts_yup = _lito_to_yup(verts_lito)
        mesh = trimesh.Trimesh(
            vertices=verts_yup,
            faces=faces,
            vertex_colors=vertex_colors,
            process=False,
        )
        return mesh
