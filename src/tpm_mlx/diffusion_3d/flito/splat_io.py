# Copyright © 2026 TPM-MLX Authors. All rights reserved.
# Licensed under the MIT License.

"""3D Gaussian Splatting (.ply and .spz) binary exporters compatible with SparkJS / standard 3DGS viewers."""

from __future__ import annotations

import gzip
import logging
import struct
from pathlib import Path
from typing import Dict, Optional, Union

import numpy as np

logger = logging.getLogger(__name__)


def _inverse_sigmoid(x: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    clipped = np.clip(x.astype(np.float32), eps, 1.0 - eps)
    return np.log(clipped / (1.0 - clipped)).astype(np.float32)


def _sh_degree_from_count(k: int) -> int:
    deg = int(round(np.sqrt(max(1, k)))) - 1
    if (deg + 1) ** 2 != k:
        raise ValueError(f"Invalid SH coefficient count per channel: {k}")
    return deg


def _normalize_gs_arrays(gs_dict: Dict[str, np.ndarray]) -> Dict[str, np.ndarray]:
    """Converts decoded FLiTo Gaussian dictionary into contiguous float32 numpy arrays."""
    xyz = np.asarray(gs_dict["xyz_w"], dtype=np.float32).reshape(-1, 3)
    n = xyz.shape[0]
    rgb_sh = np.asarray(gs_dict["rgb_sh"], dtype=np.float32).reshape(n, -1, 3)
    sh_deg = _sh_degree_from_count(rgb_sh.shape[1])

    dc = rgb_sh[:, :1, :]  # (n, 1, 3)
    rest = rgb_sh[:, 1:, :] if sh_deg > 0 else np.zeros((n, 0, 3), dtype=np.float32)  # (n, num_rest, 3)
    opacity = np.asarray(gs_dict["opacity"], dtype=np.float32).reshape(n, 1)
    scaling = np.maximum(np.asarray(gs_dict["scaling"], dtype=np.float32).reshape(n, 3), 1e-8)
    quat_wxyz = np.asarray(gs_dict["quaternion"], dtype=np.float32).reshape(n, 4)
    qnorm = np.linalg.norm(quat_wxyz, axis=-1, keepdims=True)
    quat_wxyz = np.where(qnorm > 1e-8, quat_wxyz / np.maximum(qnorm, 1e-8), np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32))

    return {
        "n": n,
        "sh_degree": sh_deg,
        "xyz": xyz,
        "dc": dc,
        "rest": rest,
        "opacity": opacity,
        "opacity_logit": _inverse_sigmoid(opacity),
        "scaling": scaling,
        "scaling_log": np.log(scaling).astype(np.float32),
        "quat_wxyz": quat_wxyz.astype(np.float32),
    }


def save_gaussians_ply(
    gs_dict: Dict[str, np.ndarray],
    output_path: Union[str, Path],
) -> Path:
    """Writes a standard 3DGS float32 binary little-endian PLY file.

    Matches the exact layout of `plibs.gs_utils.Gaussians.save_ply` (and INRIA 3DGS):
    `x, y, z, nx, ny, nz, f_dc_0..2, f_rest_*, opacity (logit), scale_0..2 (log), rot_0..3 (wxyz)`.
    """
    out_p = Path(output_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    arrs = _normalize_gs_arrays(gs_dict)
    n = arrs["n"]
    sh_deg = arrs["sh_degree"]
    num_rest = (sh_deg + 1) ** 2 - 1

    # Channel-major SH flattening: (n, k, 3) -> (n, 3*k) [all R, then G, then B]
    dc_flat = np.transpose(arrs["dc"], (0, 2, 1)).reshape(n, 3)
    if num_rest > 0:
        rest_flat = np.transpose(arrs["rest"], (0, 2, 1)).reshape(n, num_rest * 3)
    else:
        rest_flat = np.zeros((n, 0), dtype=np.float32)

    normals = np.zeros((n, 3), dtype=np.float32)
    packed = np.concatenate(
        [
            arrs["xyz"],
            normals,
            dc_flat,
            rest_flat,
            arrs["opacity_logit"],
            arrs["scaling_log"],
            arrs["quat_wxyz"],
        ],
        axis=1,
    ).astype("<f4", copy=False)

    prop_names = (
        ["x", "y", "z", "nx", "ny", "nz", "f_dc_0", "f_dc_1", "f_dc_2"]
        + [f"f_rest_{i}" for i in range(num_rest * 3)]
        + ["opacity", "scale_0", "scale_1", "scale_2", "rot_0", "rot_1", "rot_2", "rot_3"]
    )
    header_lines = [
        "ply",
        "format binary_little_endian 1.0",
        f"element vertex {n}",
        *[f"property float {name}" for name in prop_names],
        "end_header\n",
    ]
    header_bytes = "\n".join(header_lines).encode("ascii")

    with open(out_p, "wb") as f:
        f.write(header_bytes)
        f.write(np.ascontiguousarray(packed).tobytes())

    return out_p


def _encode_spz_v2_bytes(arrs: Dict[str, np.ndarray], antialiased: bool = True) -> bytes:
    """Encodes Gaussians into Niantic SPZ v2 gzip-compressed binary format.

    Supported directly by `@sparkjsdev/spark@0.1.10`.
    Header layout (16 bytes LE):
      - uint32 magic = 0x5053474e ('NGSP')
      - uint32 version = 2
      - uint32 numPoints
      - uint8  shDegree
      - uint8  fractionalBits (= 12)
      - uint8  flags (0x1 = antialiased)
      - uint8  reserved (= 0)
    Followed by:
      - positions: numPoints * 3 * int24 (LE) fixed-point * 2^12
      - alphas:    numPoints * uint8 (sigmoid(opacity_logit) * 255)
      - colors:    numPoints * 3 * uint8 ((SH_C0 * 2.0) * f_dc + 0.5 -> [0, 255])
      - scales:    numPoints * 3 * uint8 ((log_scale + 10.0) * 16.0 -> [0, 255])
      - rotations: numPoints * 3 * uint8 (unit xyz with w >= 0 -> xyz * 127.5 + 127.5)
      - sh:        numPoints * num_rest * 3 * uint8 (quantized SH rest)
    """
    n = int(arrs["n"])
    sh_deg = int(arrs["sh_degree"])
    fractional_bits = 12
    scale_factor = float(1 << fractional_bits)
    flags = 0x1 if antialiased else 0x0

    header = struct.pack("<IIIBBBB", 0x5053474E, 2, n, sh_deg, fractional_bits, flags, 0)

    # Positions: int24 LE (3 bytes each)
    pos_scaled = np.round(arrs["xyz"].astype(np.float64) * scale_factor).astype(np.int64)
    pos_scaled = np.clip(pos_scaled, -(1 << 23), (1 << 23) - 1).astype(np.int32)
    pos_u32 = pos_scaled.view(np.uint32).reshape(-1)
    pos_bytes = np.empty((pos_u32.size, 3), dtype=np.uint8)
    pos_bytes[:, 0] = (pos_u32 & 0xFF).astype(np.uint8)
    pos_bytes[:, 1] = ((pos_u32 >> 8) & 0xFF).astype(np.uint8)
    pos_bytes[:, 2] = ((pos_u32 >> 16) & 0xFF).astype(np.uint8)

    # Alphas: uint8
    alphas = np.clip(np.round(arrs["opacity"].reshape(n) * 255.0), 0, 255).astype(np.uint8)

    # Colors (DC SH): colorScale = 0.15 per Niantic SPZ spec
    dc_flat = arrs["dc"].reshape(n, 3)
    colors = np.clip(np.round((dc_flat * 0.15 + 0.5) * 255.0), 0, 255).astype(np.uint8)

    # Scales: (log_scale + 10.0) * 16.0
    scales = np.clip(np.round((arrs["scaling_log"] + 10.0) * 16.0), 0, 255).astype(np.uint8)

    # Rotations (SPZ v2 stores 3-byte xyz of unit quaternion with w >= 0)
    qwxyz = arrs["quat_wxyz"]
    sign = np.where(qwxyz[:, :1] < 0.0, -1.0, 1.0)
    qxyz = qwxyz[:, 1:4] * sign
    rots = np.clip(np.round((qxyz * 127.5) + 127.5), 0, 255).astype(np.uint8)

    # SH rest: bucketed quantization matching Niantic SPZ v2 spec (5 bits for degree 1, 4 bits for rest)
    rest = arrs["rest"]  # (n, num_rest, 3) channel-innermost (matches SPZ spec)
    if rest.shape[1] > 0:
        sh_q = np.clip(np.round(rest.reshape(-1) * 128.0 + 128.0), 0, 255).astype(np.uint8)
        # Apply SPZ quantization buckets (first 3 coeffs = 8-step/5-bit, rest = 16-step/4-bit)
        sh_3d = sh_q.reshape(n, rest.shape[1], 3)
        deg1_end = min(3, rest.shape[1])
        if deg1_end > 0:
            sh_3d[:, :deg1_end, :] = np.clip(np.round(sh_3d[:, :deg1_end, :] / 8.0) * 8.0, 0, 255).astype(np.uint8)
        if rest.shape[1] > deg1_end:
            sh_3d[:, deg1_end:, :] = np.clip(np.round(sh_3d[:, deg1_end:, :] / 16.0) * 16.0, 0, 255).astype(np.uint8)
        sh_bytes = sh_3d.tobytes()
    else:
        sh_bytes = b""

    payload = header + pos_bytes.tobytes() + alphas.tobytes() + colors.tobytes() + scales.tobytes() + rots.tobytes() + sh_bytes
    return gzip.compress(payload, compresslevel=6)


def save_gaussians_spz(
    gs_dict: Dict[str, np.ndarray],
    output_path: Union[str, Path],
    antialiased: bool = True,
) -> Path:
    """Writes a compressed `.spz` 3D Gaussian Splat file.

    Uses the native `spz` package if installed, otherwise writes a clean
    pure-Python SPZ v2 file compatible with SparkJS (`@sparkjsdev/spark@0.1.10`).
    """
    out_p = Path(output_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    arrs = _normalize_gs_arrays(gs_dict)

    try:
        import spz  # type: ignore

        cloud = spz.GaussianCloud()
        cloud.num_points = arrs["n"]
        cloud.sh_degree = arrs["sh_degree"]
        cloud.antialiased = antialiased
        cloud.positions = np.ascontiguousarray(arrs["xyz"].reshape(-1), dtype=np.float32)
        cloud.scales = np.ascontiguousarray(arrs["scaling_log"].reshape(-1), dtype=np.float32)
        # spz expects xyzw
        qxyzw = arrs["quat_wxyz"][:, [1, 2, 3, 0]]
        cloud.rotations = np.ascontiguousarray(qxyzw.reshape(-1), dtype=np.float32)
        cloud.alphas = np.ascontiguousarray(arrs["opacity_logit"].reshape(-1), dtype=np.float32)
        cloud.colors = np.ascontiguousarray(arrs["dc"].reshape(-1), dtype=np.float32)
        if arrs["rest"].shape[1] > 0:
            cloud.sh = np.ascontiguousarray(arrs["rest"].reshape(-1), dtype=np.float32)
        spz.save_spz(cloud, str(out_p))
        return out_p
    except ImportError:
        pass
    except Exception as exc:
        logger.debug(f"Native spz writer failed ({exc}); using pure-Python SPZ v2 fallback.")

    out_p.write_bytes(_encode_spz_v2_bytes(arrs, antialiased=antialiased))
    return out_p
