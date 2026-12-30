"""Offline unit tests for Apple FLiTo native MLX 3D integration."""

from __future__ import annotations

import gzip
import struct
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
import trimesh
from fastapi.testclient import TestClient
from PIL import Image

from tpm_mlx import state
from tpm_mlx.diffusion_3d.flito import (
    is_flito_model,
    save_gaussians_ply,
    save_gaussians_spz,
)
from tpm_mlx.diffusion_3d.mesh_extract import export_mesh_files
from tpm_mlx.engine_3d import MLX3DEngine
from tpm_mlx.routes.models import KNOWN_3D_MODELS
from tpm_mlx.schemas.threed import ThreeDGenerationRequest
from tpm_mlx.server import app
from tpm_mlx.utils import estimate_required_memory_gb


def _synthetic_gs(n: int = 32, sh_deg: int = 3):
    rng = np.random.default_rng(42)
    k = (sh_deg + 1) ** 2
    q = rng.normal(size=(n, 4)).astype(np.float32)
    q /= np.linalg.norm(q, axis=-1, keepdims=True)
    return {
        "xyz_w": rng.uniform(-0.8, 0.8, size=(n, 3)).astype(np.float32),
        "rgb_sh": rng.uniform(-1.0, 1.0, size=(n, k, 3)).astype(np.float32),
        "opacity": rng.uniform(0.1, 0.99, size=(n, 1)).astype(np.float32),
        "scaling": rng.uniform(0.002, 0.02, size=(n, 3)).astype(np.float32),
        "quaternion": q,
    }


def test_flito_discovery_and_memory_admission():
    assert is_flito_model("apple/FLiTo") is True
    assert is_flito_model("apple/FLiTo:4step-dmd") is True
    assert is_flito_model("dgrauet/hunyuan3d-2.1-mlx") is False
    assert state.is_3d_repo("apple/FLiTo") is True
    assert state.is_image_repo("apple/FLiTo") is False
    assert "apple/FLiTo" in KNOWN_3D_MODELS
    assert estimate_required_memory_gb("3d", "apple/FLiTo") == 8.0
    assert estimate_required_memory_gb("3d", "dgrauet/hunyuan3d-2.1-mlx") == 16.0


def test_splat_ply_and_spz_exporters(tmp_path):
    gs = _synthetic_gs(n=24, sh_deg=3)
    ply_p = save_gaussians_ply(gs, tmp_path / "test.ply")
    spz_p = save_gaussians_spz(gs, tmp_path / "test.spz")

    assert ply_p.is_file()
    raw_ply = ply_p.read_bytes()
    header_end = raw_ply.index(b"end_header\n") + len(b"end_header\n")
    header = raw_ply[:header_end].decode("ascii")
    assert "element vertex 24" in header
    assert "property float f_dc_0" in header
    assert "property float f_rest_44" in header
    assert "property float rot_3" in header
    # 62 float32 properties * 4 bytes * 24 vertices
    assert len(raw_ply) - header_end == 24 * 62 * 4

    assert spz_p.is_file()
    raw_spz = gzip.decompress(spz_p.read_bytes())
    magic, version, num_pts, sh_deg, frac_bits, flags, _ = struct.unpack_from("<IIIBBBB", raw_spz, 0)
    assert magic == 0x5053474E
    assert version in (2, 3)
    assert num_pts == 24
    assert sh_deg == 3
    assert frac_bits == 12
    assert flags == 1


def test_export_mesh_files_preserves_flito_vertex_colors(tmp_path):
    verts = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0]], dtype=np.float32)
    faces = np.array([[0, 1, 2]], dtype=np.int64)
    colors = np.array([[255, 0, 0, 255], [0, 255, 0, 255], [0, 0, 255, 255]], dtype=np.uint8)
    mesh = trimesh.Trimesh(vertices=verts, faces=faces, vertex_colors=colors, process=False)

    with patch("tpm_mlx.diffusion_3d.mesh_extract.bake_mesh_uv_texture") as mock_bake:
        out = export_mesh_files(mesh, tmp_path / "vc_test", formats=["glb"])
        mock_bake.assert_not_called()
        assert "glb" in out
        assert Path(out["glb"]).is_file()


def test_mlx_3d_engine_flito_dispatch_and_urls(tmp_path):
    src_img = tmp_path / "obj.png"
    Image.new("RGB", (64, 64), (200, 80, 40)).save(src_img)

    fake_pipe = MagicMock()

    def _fake_generate(image, steps, seed, auto_remove_bg, decode_sdf_mesh, output_base_path, export_formats):
        base = Path(output_base_path)
        ply = base.with_suffix(".ply")
        spz = base.with_suffix(".spz")
        ply.write_bytes(b"ply-mock")
        spz.write_bytes(b"spz-mock")
        mesh = trimesh.creation.box(extents=(1.0, 1.0, 1.0))
        mesh.visual = trimesh.visual.ColorVisuals(
            mesh, vertex_colors=np.full((len(mesh.vertices), 4), 200, dtype=np.uint8)
        )
        return {
            "mesh": mesh,
            "gaussian_count": 12345,
            "occupied_cells": 200,
            "ply_path": ply,
            "spz_path": spz,
            "timing_breakdown": {"dit_sample_s": 1.1, "gs_decode_s": 0.9},
            "steps_used": steps or 1,
        }

    fake_pipe.generate.side_effect = _fake_generate

    with patch("tpm_mlx.engine_3d.FLiToPipeline.from_pretrained", return_value=fake_pipe):
        eng = MLX3DEngine(model_id="apple/FLiTo")
        eng.load_pipeline("apple/FLiTo")
        assert eng.is_loaded is True

        req = ThreeDGenerationRequest(
            model="apple/FLiTo",
            image=str(src_img),
            export_formats=["glb"],
        )
        resp, files = eng.generate_mesh(req, output_dir=tmp_path)

    assert resp.model == "apple/FLiTo"
    item = resp.data[0]
    assert item.glb_url.endswith(".glb")
    assert item.ply_url.endswith(".ply")
    assert item.spz_url.endswith(".spz")
    assert resp.tpm_metrics.backend == "flito-mlx"
    assert resp.tpm_metrics.gaussian_count == 12345
    assert resp.tpm_metrics.faces == 12
    assert "glb" in files and "ply" in files and "spz" in files


def test_3d_api_accepts_flito_async_and_sync(tmp_path):
    src_img = tmp_path / "obj.png"
    Image.new("RGB", (64, 64), (10, 120, 200)).save(src_img)

    fake_eng = MagicMock()
    from tpm_mlx.schemas.threed import ThreeDGenerationResponse, ThreeDMetrics, ThreeDModelItem

    fake_eng.generate_mesh.return_value = (
        ThreeDGenerationResponse(
            created=1798600000,
            model="apple/FLiTo",
            data=[ThreeDModelItem(glb_url="/models_3d/f.glb", ply_url="/models_3d/f.ply", spz_url="/models_3d/f.spz")],
            tpm_metrics=ThreeDMetrics(
                generation_time_s=3.2,
                faces=5000,
                vertices=2500,
                peak_memory_gb=7.1,
                gaussian_count=65536,
                backend="flito-mlx",
            ),
        ),
        {},
    )

    client = TestClient(app)
    with patch("tpm_mlx.state.get_or_load_3d_engine", return_value=fake_eng):
        r_sync = client.post(
            "/v1/3d/generations",
            json={"model": "apple/FLiTo", "image": str(src_img), "export_formats": ["glb", "ply", "spz"]},
        )
        assert r_sync.status_code == 200
        body = r_sync.json()
        assert body["model"] == "apple/FLiTo"
        assert body["data"][0]["spz_url"] == "/models_3d/f.spz"
        assert body["tpm_metrics"]["backend"] == "flito-mlx"

        r_async = client.post(
            "/v1/3d/generations?async=true",
            json={"model": "apple/FLiTo", "image": str(src_img)},
        )
        assert r_async.status_code == 202
        assert r_async.json()["model"] == "apple/FLiTo"


def test_flito_preprocess_uniform_black_bg_fallback():
    """When rembg returns an all-opaque square (or pseudo-RGBA has alpha 172..255), flood-fill isolates the foreground."""
    from tpm_mlx.diffusion_3d.flito.flito_pipeline import _preprocess_image_rgba

    h, w = 256, 256
    yy, xx = np.mgrid[0:h, 0:w]
    img_np = np.zeros((h, w, 3), dtype=np.uint8)
    circle = (xx - 128) ** 2 + (yy - 128) ** 2 <= 96**2
    img_np[circle] = [60, 140, 230]
    src_img = Image.fromarray(img_np, mode="RGB")

    # Case 1: RGB image where rembg u2net returns a 100% opaque square mask
    opaque_rgba = Image.fromarray(np.dstack([img_np, np.full((h, w), 255, dtype=np.uint8)]), mode="RGBA")
    with patch("rembg.remove", return_value=opaque_rgba):
        rgba = _preprocess_image_rgba(src_img, size=256, auto_remove_bg=True)

    alpha = rgba[..., 3]
    border = np.concatenate([alpha[:4].ravel(), alpha[-4:].ravel(), alpha[:, :4].ravel(), alpha[:, -4:].ravel()])
    assert float(border.max()) == 0.0
    fg_frac = float((alpha > 0.5).mean())
    assert 0.40 <= fg_frac <= 0.65, f"Unexpected fg_frac={fg_frac}"

    # Case 2: Pseudo-RGBA image with noisy opaque alpha (e.g. 172..255 from mflux/Qwen-Image)
    pseudo_a = np.full((h, w), 255, dtype=np.uint8)
    pseudo_a[0, 0] = 172
    pseudo_rgba_img = Image.fromarray(np.dstack([img_np, pseudo_a]), mode="RGBA")
    with patch("rembg.remove", return_value=opaque_rgba) as mock_rm:
        rgba2 = _preprocess_image_rgba(pseudo_rgba_img, size=256, auto_remove_bg=True)
    assert mock_rm.called, "Pseudo-RGBA image must still run background removal"
    alpha2 = rgba2[..., 3]
    border2 = np.concatenate([alpha2[:4].ravel(), alpha2[-4:].ravel(), alpha2[:, :4].ravel(), alpha2[:, -4:].ravel()])
    assert float(border2.max()) == 0.0
