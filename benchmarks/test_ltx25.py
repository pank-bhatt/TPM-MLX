"""Unit tests for native LTX-2.5 / LTX-2.3 integration in TPM-MLX."""

from __future__ import annotations

import asyncio
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

from tpm_mlx.diffusion_video.ltx2_pipeline import (
    LTX2Pipeline,
    _build_tile_count,
    align_ltx2_dimensions,
    resolve_ltx2_model_path,
)
from tpm_mlx.engine_video import MLXVideoEngine, RESOLUTION_PRESETS
from tpm_mlx.schemas.video import SceneDirectorRequest, VideoGenerationRequest
from tpm_mlx.utils import estimate_required_memory_gb


def test_align_ltx2_dimensions_two_stage_and_legacy():
    # Two-stage snaps to multiples of 64, frames to 8k+1
    assert align_ltx2_dimensions(1280, 720, 73, two_stage=True) == (1280, 704, 73)
    assert align_ltx2_dimensions(1920, 1080, 121, two_stage=True) == (1920, 1024, 121)
    assert align_ltx2_dimensions(640, 384, 70, two_stage=True) == (640, 384, 73)
    # Legacy snaps to multiples of 32
    assert align_ltx2_dimensions(832, 480, 49, two_stage=False) == (832, 480, 49)


def test_resolve_ltx2_model_path_extra_dirs_and_env(tmp_path, monkeypatch):
    pack = tmp_path / "ltx-2.5-mlx-q4"
    pack.mkdir()
    (pack / "split_model.json").write_text("{}")

    monkeypatch.delenv("TPM_LTX_MODEL_DIR", raising=False)
    monkeypatch.setenv("TPM_EXTRA_MODELS_DIRS", str(tmp_path))
    assert resolve_ltx2_model_path("dgrauet/ltx-2.5-mlx-q4") == str(pack)

    # Direct path wins
    assert resolve_ltx2_model_path(str(pack)) == str(pack)

    # Unknown repo falls back to HF repo string
    assert resolve_ltx2_model_path("dgrauet/ltx-9.9-nonexistent") == "dgrauet/ltx-9.9-nonexistent"

    # TPM_LTX_MODEL_DIR override
    monkeypatch.delenv("TPM_EXTRA_MODELS_DIRS", raising=False)
    monkeypatch.setenv("TPM_LTX_MODEL_DIR", str(pack))
    assert resolve_ltx2_model_path("dgrauet/ltx-2.5-mlx-q4") == str(pack)


def test_modality_tiling_opt_in_only():
    # Default: untiled even at 1080p and 169+ frames (avoids spatial duplication / temporal splits)
    assert _build_tile_count(1280, 704, 73) is None
    assert _build_tile_count(1920, 1024, 73) is None
    assert _build_tile_count(1280, 704, 169) is None

    # Explicit opt-in still configures TileCountConfig
    tc_hd = _build_tile_count(1920, 1024, 73, tile_spatial=2, tile_overlap=4)
    assert tc_hd is not None
    assert tc_hd.width.num_tiles == 2
    assert tc_hd.height.num_tiles == 2
    assert tc_hd.frames.num_tiles == 1

    tc_long = _build_tile_count(1280, 704, 169, tile_frames=2, tile_overlap=4)
    assert tc_long is not None
    assert tc_long.frames.num_tiles == 2
    assert tc_long.width.num_tiles == 1


def test_ltx25_auto_chain_extend_over_121_frames(tmp_path):
    base_calls = []
    extend_calls = []

    class FakeDistilledPipeline:
        def __init__(self, **kwargs):
            self.verbose = True
            self.generate_audio = False

        def generate_and_save(self, **kwargs):
            base_calls.append(kwargs)
            Path(kwargs["output_path"]).write_bytes(b"base-mp4")

    def fake_extend(self, **kwargs):
        extend_calls.append(kwargs)
        Path(kwargs["output_path"]).write_bytes(b"extended-mp4")
        return {"output_path": str(kwargs["output_path"]), "peak_memory_gb": 25.0}

    with patch("ltx_pipelines_mlx.distilled.DistilledPipeline", FakeDistilledPipeline), \
         patch.object(LTX2Pipeline, "extend", fake_extend):
        pipe = LTX2Pipeline(model_repo="dgrauet/ltx-2.5-mlx-q4")
        out_mp4 = tmp_path / "long_7s.mp4"
        meta = pipe.generate(
            prompt="Alpine train",
            output_path=out_mp4,
            width=1280,
            height=704,
            num_frames=169,
            fps=24,
            seed=2028,
        )

    assert len(base_calls) == 1
    assert base_calls[0]["num_frames"] == 121
    assert len(extend_calls) == 1
    assert extend_calls[0]["extend_frames"] == 6  # (169 - 121) / 8 = 6 latent frames
    assert meta["num_frames"] == 169
    assert meta["pipeline_mode"] == "distilled+extend"
    assert out_mp4.exists()


def test_ltx25_backend_selection_and_ram_estimate():
    p25 = LTX2Pipeline(model_repo="dgrauet/ltx-2.5-mlx-q4")
    assert p25.backend == "ltx_pipelines_mlx"

    p23 = LTX2Pipeline(model_repo="dgrauet/ltx-2.3-mlx-q4")
    assert p23.backend == "ltx_pipelines_mlx"

    p20 = LTX2Pipeline(model_repo="Lightricks/LTX-2")
    assert p20.backend == "mlx_video"

    assert estimate_required_memory_gb("video", "dgrauet/ltx-2.5-mlx-q4") == 18.0
    assert estimate_required_memory_gb("video", "Lightricks/LTX-2") == 28.0
    assert RESOLUTION_PRESETS["1080p"] == (1920, 1024)


def test_engine_video_dispatches_ltx25_with_low_ram_and_audio(tmp_path):
    called = {}

    class FakeDistilledPipeline:
        def __init__(self, **kwargs):
            called["init"] = kwargs
            self.verbose = True
            self.generate_audio = False

        def generate_and_save(self, **kwargs):
            called["gen"] = kwargs
            called["generate_audio"] = self.generate_audio
            Path(kwargs["output_path"]).write_bytes(b"fake-mp4-bytes")

    with patch("ltx_pipelines_mlx.distilled.DistilledPipeline", FakeDistilledPipeline):
        eng = MLXVideoEngine(model_id="dgrauet/ltx-2.5-mlx-q4")
        req = VideoGenerationRequest(
            model="dgrauet/ltx-2.5-mlx-q4",
            prompt="Alpine train crossing stone viaduct",
            resolution="720p",
            num_frames=73,
            fps=24,
            seed=2028,
            audio=True,
            low_ram=True,
        )
        res = eng.generate(req, output_dir=tmp_path, task_id="test_ltx25_01")

    assert res.model == "dgrauet/ltx-2.5-mlx-q4"
    assert res.tpm_metrics.resolution == "1280x704"
    assert res.tpm_metrics.total_frames == 73
    assert called["init"]["low_memory"] is True
    assert called["init"]["low_ram_streaming"] is True
    assert called["generate_audio"] is True
    assert called["gen"]["width"] == 1280
    assert called["gen"]["height"] == 704
    assert called["gen"]["num_frames"] == 73
    assert (tmp_path / "test_ltx25_01.mp4").exists()


def test_director_skip_anchor_and_ltx25_native_audio():
    from tpm_mlx.director_video import SceneDirectorPipeline

    captured_vid_req = {}

    class FakeVidEngine:
        def generate(self, vid_req, task_id=None):
            captured_vid_req["req"] = vid_req
            return SimpleNamespace(
                data=[SimpleNamespace(video_url="/videos/shot_ltx25.mp4")],
            )

    async def _fake_load_vid(_model_id):
        return FakeVidEngine()

    async def _fail_if_image_loaded(_model_id):
        raise AssertionError("Stage 1 image engine should not be loaded when skip_anchor=True")

    director = SceneDirectorPipeline()
    req = SceneDirectorRequest(
        scene_prompt="A crimson vintage train crossing a sunlit alpine viaduct",
        video_model="dgrauet/ltx-2.5-mlx-q4",
        skip_anchor=True,
        native_audio=True,
        width=640,
        height=384,
        num_frames=73,
        fps=24,
        seed=2028,
    )

    with patch("tpm_mlx.state.get_or_load_video_engine", side_effect=_fake_load_vid), \
         patch("tpm_mlx.state.get_or_load_image_engine", side_effect=_fail_if_image_loaded):
        resp = asyncio.run(director.execute_scene(req, task_id="shot_ltx25"))

    assert resp.status == "completed"
    assert resp.model == "dgrauet/ltx-2.5-mlx-q4"
    assert resp.has_audio is True
    assert resp.anchor_image_url is None
    assert captured_vid_req["req"].image_url is None
    assert captured_vid_req["req"].audio is True
    assert captured_vid_req["req"].steps is None
