# Copyright © 2026 TPM-MLX Authors. All rights reserved.

"""Unit tests for video engine upgrades: LTX-2, Wan2.2 shift/LoRA/I2V, continuity gating, peak telemetry."""

import asyncio
from pathlib import Path
from unittest.mock import MagicMock, patch

import mlx.core as mx
import numpy as np
import pytest
from PIL import Image

from tpm_mlx.diffusion_video.ltx2_pipeline import LTX2Pipeline, align_ltx2_dimensions
from tpm_mlx.diffusion_video.wan22_pipeline import Wan22Pipeline
from tpm_mlx.director_video import SceneDirectorPipeline
from tpm_mlx.engine_video import MLXVideoEngine, _parse_loras, is_ltx2_model
from tpm_mlx.schemas.video import (
    ChainedDirectorRequest,
    ChainedShot,
    VideoGenerationRequest,
    VideoGenerationResponse,
    VideoItem,
    VideoMetrics,
)


# ---------------------------------------------------------------------------
# 1. LTX-2 Pipeline & Engine Dispatch
# ---------------------------------------------------------------------------

def test_align_ltx2_dimensions():
    assert align_ltx2_dimensions(770, 520, 95) == (768, 512, 97)
    assert align_ltx2_dimensions(1280, 720, 121) == (1280, 704, 121)
    assert align_ltx2_dimensions(16, 16, 1) == (32, 32, 1)


def test_ltx2_pipeline_and_engine_dispatch(tmp_path):
    assert is_ltx2_model("Lightricks/LTX-2") is True
    assert is_ltx2_model("PocketAiHub/Wan2.2-T2V-A14B-MLX") is False

    out_mp4 = tmp_path / "ltx_out.mp4"
    start_png = tmp_path / "start.png"
    end_png = tmp_path / "end.png"
    Image.new("RGB", (96, 64), color=(100, 150, 200)).save(start_png)
    Image.new("RGB", (96, 64), color=(200, 150, 100)).save(end_png)

    with patch("mlx_video.models.ltx_2.generate.generate_video") as mock_gen, \
         patch("mlx.core.get_peak_memory", return_value=int(6.5 * 1e9)):
        def _fake_gen(**kwargs):
            Path(kwargs["output_path"]).write_bytes(b"fake_ltx_mp4")

        mock_gen.side_effect = _fake_gen

        engine = MLXVideoEngine(model_id="Lightricks/LTX-2")
        engine.load_pipeline("Lightricks/LTX-2")
        assert engine.is_loaded is True
        assert isinstance(engine.ltx2_pipeline, LTX2Pipeline)

        req = VideoGenerationRequest(
            model="Lightricks/LTX-2",
            prompt="Goku flying over Namek with thunderous roaring wind",
            width=770,
            height=520,
            num_frames=95,
            fps=24,
            image_url=str(start_png),
            end_image_url=str(end_png),
            audio=True,
            pipeline_mode="distilled",
            loras=[{"path": "/tmp/distill.safetensors", "strength": 0.8}],
        )
        resp = engine.generate(req, output_dir=tmp_path, task_id="ltx_test_01")

        assert mock_gen.called
        kw = mock_gen.call_args.kwargs
        assert kw["width"] == 768
        assert kw["height"] == 512
        assert kw["num_frames"] == 97
        assert kw["num_inference_steps"] == 8
        assert kw["audio"] is True
        assert kw["image"] == str(start_png.resolve())
        assert kw["end_image"] == str(end_png.resolve())
        assert kw["lora_path"] == "/tmp/distill.safetensors"
        assert kw["lora_strength"] == 0.8
        assert resp.tpm_metrics.peak_memory_gb == 6.5
        assert resp.tpm_metrics.resolution == "768x512"
        assert resp.tpm_metrics.total_frames == 97


# ---------------------------------------------------------------------------
# 2. Wan2.2 Shift Resolution & LoRA Parsing
# ---------------------------------------------------------------------------

def test_wan22_resolve_shift():
    assert Wan22Pipeline.resolve_shift(368, None) == 5.0
    assert Wan22Pipeline.resolve_shift(480, None) == 5.0
    assert Wan22Pipeline.resolve_shift(720, None) == 12.0
    assert Wan22Pipeline.resolve_shift(480, 9.5) == 9.5


def test_parse_loras():
    assert _parse_loras(None) is None
    assert _parse_loras([]) is None
    parsed = _parse_loras([
        {"path": "/tmp/lightx2v.safetensors", "strength": 0.75},
        {"path": "/tmp/style.safetensors"},
    ])
    assert parsed == [
        ("/tmp/lightx2v.safetensors", 0.75),
        ("/tmp/style.safetensors", 1.0),
    ]


# ---------------------------------------------------------------------------
# 3. Wan2.2 Real I2V Mask-Blend, LoRA Forwarding & Peak Telemetry
# ---------------------------------------------------------------------------

def test_wan22_i2v_lora_and_peak_memory(tmp_path):
    anchor = tmp_path / "anchor.png"
    Image.new("RGB", (64, 64), color="orange").save(anchor)

    mock_wan_model = MagicMock()
    mock_wan_model.embed_text.return_value = mx.zeros((1, 4, 16))
    mock_wan_model.prepare_cross_kv.return_value = []
    mock_wan_model.prepare_rope.return_value = []
    # Return tensor of latent shape (16, 2, 4, 4) for B=1 call
    def _fake_forward(x_list, **kwargs):
        return [mx.zeros_like(x_list[0]) for _ in x_list]

    mock_vae_enc = MagicMock()
    # WanVAE(z_dim=16, encoder=True) returns channels-first [1, C=16, 1, H_lat=4, W_lat=4]
    mock_vae_enc.encode.return_value = mx.ones((1, 16, 1, 4, 4)) * 0.5

    mock_vae_dec = MagicMock()
    # [1, 3, T=5, H=32, W=32]
    mock_vae_dec.decode_tiled.return_value = mx.zeros((1, 3, 5, 32, 32))

    fake_cfg = MagicMock()
    fake_cfg.patch_size = (1, 2, 2)
    fake_cfg.vae_stride = (4, 8, 8)
    fake_cfg.vae_z_dim = 16
    fake_cfg.num_train_timesteps = 1000
    fake_cfg.boundary = 0.875
    fake_cfg.dual_model = True

    pipe = Wan22Pipeline.__new__(Wan22Pipeline)
    pipe.cfg = fake_cfg
    pipe.quantization = {"bits": 4, "group_size": 64}
    pipe.paths = {
        "high_noise": tmp_path / "high.safetensors",
        "low_noise": tmp_path / "low.safetensors",
        "vae": tmp_path / "vae.safetensors",
        "t5": tmp_path / "t5.safetensors",
    }
    pipe.last_peak_memory_gb = 0.0

    with patch.object(pipe, "encode_text_prompt", return_value=(mx.zeros((1, 4, 16)), mx.zeros((1, 4, 16)))), \
         patch("mlx_video.models.wan_2.utils.load_vae_encoder", return_value=mock_vae_enc), \
         patch("tpm_mlx.diffusion_video.wan22_pipeline.load_wan_model", return_value=mock_wan_model) as mock_load_wan, \
         patch("tpm_mlx.diffusion_video.wan22_pipeline.load_vae_decoder", return_value=mock_vae_dec), \
         patch("mlx.core.compile", return_value=_fake_forward), \
         patch("mlx.core.get_peak_memory", return_value=int(8.2 * 1e9)), \
         patch("tpm_mlx.diffusion_video.wan22_pipeline.reclaim_metal_memory"):
        frames = pipe.generate_t2v(
            prompt="Goku charging golden ki",
            num_frames=5,
            width=32,
            height=32,
            steps=4,
            guide_scale=1.0,
            profile="performance",
            image_path=str(anchor),
            loras=[("/tmp/shared.safetensors", 1.0)],
            loras_high=[("/tmp/high.safetensors", 0.9)],
            loras_low=[("/tmp/low.safetensors", 0.8)],
        )

    assert frames.shape == (5, 32, 32, 3)
    assert frames.dtype == np.uint8
    assert abs(pipe.last_peak_memory_gb - 8.2) < 1e-6
    assert mock_vae_enc.encode.called

    # Verify explicit low-memory tiling config passed to VAE decoder
    tiling_cfg = mock_vae_dec.decode_tiled.call_args.kwargs["tiling_config"]
    assert tiling_cfg is not None
    assert tiling_cfg.spatial_config.tile_size_in_pixels == 256
    assert tiling_cfg.spatial_config.tile_overlap_in_pixels == 64
    assert tiling_cfg.temporal_config.tile_size_in_frames == 24
    assert tiling_cfg.temporal_config.tile_overlap_in_frames == 8

    # Verify expert-specific LoRA lists were forwarded properly
    assert mock_load_wan.call_count == 2
    high_loras = mock_load_wan.call_args_list[0].kwargs["loras"]
    low_loras = mock_load_wan.call_args_list[1].kwargs["loras"]
    assert high_loras == [("/tmp/shared.safetensors", 1.0), ("/tmp/high.safetensors", 0.9)]
    assert low_loras == [("/tmp/shared.safetensors", 1.0), ("/tmp/low.safetensors", 0.8)]


# ---------------------------------------------------------------------------
# 4. Director Continuity Gating for I2V image_url
# ---------------------------------------------------------------------------

def test_director_gates_image_url_by_continuity(tmp_path):
    req = ChainedDirectorRequest(
        narrative_concept="Goku vs Frieza",
        model="PocketAiHub/Wan2.2-T2V-A14B-MLX",
        resolution="480p",
        shift=5.0,
        loras=[{"path": "/tmp/fast.safetensors", "strength": 1.0}],
        shots=[
            ChainedShot(prompt="Shot 1 Goku", duration_s=1.0, continuity_with_previous=False),
            ChainedShot(prompt="Shot 2 Frieza cut", duration_s=1.0, continuity_with_previous=False),
            ChainedShot(prompt="Shot 3 Frieza continuation", duration_s=1.0, continuity_with_previous=True),
        ],
    )

    captured_reqs = []

    def _fake_generate(v_req, task_id=None):
        captured_reqs.append(v_req)
        return VideoGenerationResponse(
            created=0,
            data=[VideoItem(video_url="/videos/fake_shot.mp4")],
            tpm_metrics=VideoMetrics(
                generation_time_s=1.0,
                fps_generated=16.0,
                total_frames=17,
                peak_memory_gb=9.5,
                resolution="832x480",
            ),
        )

    mock_eng = MagicMock()
    mock_eng.generate.side_effect = _fake_generate

    from tpm_mlx import state
    fake_mp4 = state.videos_dir / "fake_shot.mp4"
    fake_mp4.write_bytes(b"fake")

    pipeline = SceneDirectorPipeline()
    with patch("tpm_mlx.state.get_or_load_video_engine", return_value=mock_eng), \
         patch("subprocess.run", return_value=MagicMock(returncode=0)):
        res = asyncio.run(pipeline.execute_chained_sequence(req, task_id="chain_gate_test"))

    assert res.status == "completed"
    assert len(captured_reqs) == 3
    # Shot 1: no anchor
    assert captured_reqs[0].image_url is None
    # Shot 2: continuity_with_previous=False -> MUST NOT anchor to Goku's tail frame!
    assert captured_reqs[1].image_url is None
    # Shot 3: continuity_with_previous=True -> MUST anchor to Shot 2's tail frame!
    assert captured_reqs[2].image_url is not None
    assert "tail_chain_gate_test_shot_02.png" in captured_reqs[2].image_url
    # Shift and LoRAs forwarded to every shot
    assert captured_reqs[0].shift == 5.0
    assert captured_reqs[0].loras == [{"path": "/tmp/fast.safetensors", "strength": 1.0}]
    # Master peak memory rolls up max across shots instead of 0.0
    assert res.tpm_metrics.peak_memory_gb == 9.5

    if fake_mp4.exists():
        fake_mp4.unlink()


def test_fast_preset_auto_configures_steps_cfg_shift(tmp_path):
    lora_dir = tmp_path / "Wan2.2-Distill-Loras"
    lora_dir.mkdir()
    l_high = lora_dir / "wan2.2_t2v_A14b_high_noise_lora_rank64_lightx2v_4step_1217.safetensors"
    l_low = lora_dir / "wan2.2_t2v_A14b_low_noise_lora_rank64_lightx2v_4step_1217.safetensors"
    l_high.write_bytes(b"fake_high")
    l_low.write_bytes(b"fake_low")

    mock_wan22 = MagicMock()
    mock_wan22.paths = {"root": tmp_path / "Wan2.2-T2V-A14B-MLX"}
    mock_wan22.last_peak_memory_gb = 12.4
    mock_wan22.generate_t2v.return_value = np.zeros((5, 368, 640, 3), dtype=np.uint8)

    eng = MLXVideoEngine(model_id="PocketAiHub/Wan2.2-T2V-A14B-MLX")
    eng.wan22_pipeline = mock_wan22

    req = VideoGenerationRequest(
        model="PocketAiHub/Wan2.2-T2V-A14B-MLX",
        prompt="Lord Frieza charging death beam",
        resolution="preview",
        num_frames=5,
        preset="fast",
    )
    with patch("tpm_mlx.engine_video.DEFAULT_LIGHTX2V_LORA_DIR", lora_dir):
        resp = eng.generate(req, output_dir=tmp_path, task_id="fast_preset_test")

    kw = mock_wan22.generate_t2v.call_args.kwargs
    assert kw["steps"] == 4
    assert kw["guide_scale"] == (1.0, 1.0)
    assert kw["shift"] == 5.0
    assert kw["loras_high"] == [(str(l_high), 1.0)]
    assert kw["loras_low"] == [(str(l_low), 1.0)]
    assert resp.tpm_metrics.peak_memory_gb == 12.4
    assert resp.tpm_metrics.total_frames == 5


def test_resolve_lightx2v_lora_pair_env_and_extra_dirs(tmp_path, monkeypatch):
    from tpm_mlx.engine_video import (
        LIGHTX2V_T2V_HIGH,
        LIGHTX2V_T2V_LOW,
        resolve_lightx2v_lora_pair,
    )

    lora_dir = tmp_path / "custom_loras"
    lora_dir.mkdir()
    l_high = lora_dir / LIGHTX2V_T2V_HIGH
    l_low = lora_dir / LIGHTX2V_T2V_LOW
    l_high.write_bytes(b"h")
    l_low.write_bytes(b"l")

    monkeypatch.setattr("tpm_mlx.engine_video.DEFAULT_LIGHTX2V_LORA_DIR", None)
    monkeypatch.setenv("TPM_LIGHTX2V_LORA_DIR", str(lora_dir))
    monkeypatch.delenv("TPM_EXTRA_MODELS_DIRS", raising=False)
    assert resolve_lightx2v_lora_pair() == (l_high, l_low)

    # Also resolves <extra_dir>/Wan2.2-Distill-Loras
    ssd_root = tmp_path / "ssd_models"
    sub = ssd_root / "Wan2.2-Distill-Loras"
    sub.mkdir(parents=True)
    s_high = sub / LIGHTX2V_T2V_HIGH
    s_low = sub / LIGHTX2V_T2V_LOW
    s_high.write_bytes(b"h")
    s_low.write_bytes(b"l")
    monkeypatch.delenv("TPM_LIGHTX2V_LORA_DIR", raising=False)
    monkeypatch.setenv("TPM_EXTRA_MODELS_DIRS", str(ssd_root))
    assert resolve_lightx2v_lora_pair() == (s_high, s_low)

    # Cleanly returns (None, None) when missing
    monkeypatch.delenv("TPM_EXTRA_MODELS_DIRS", raising=False)
    monkeypatch.setattr(Path, "home", lambda: tmp_path / "empty_home")
    assert resolve_lightx2v_lora_pair() == (None, None)


# ---------------------------------------------------------------------------
# 5. Director v2: Style-First Ordering, Cast Injection, Dramatic Split & Anchor Override
# ---------------------------------------------------------------------------

def test_director_style_first_cast_and_lighting(caplog):
    import logging
    from tpm_mlx.director_video import compose_chained_shot_prompt

    shot = ChainedShot(
        prompt="Goku lunges forward punching Frieza mid-air over volcanic Namek",
        camera_motion="handheld",
        shot_scale="wide_shot",
        lighting="dramatic_split",
    )
    prompt = compose_chained_shot_prompt(
        shot=shot,
        style_prefix="90s Dragon Ball Z anime",
        characters={
            "Goku": "spiky golden blonde hair, torn orange gi",
            "Frieza": "glossy white biomechanical body, purple dome head",
            "Vegeta": "royal blue armor",
        },
        is_continuation=False,
    )
    # Style prefix leads BEFORE framing tokens
    assert prompt.startswith("90s Dragon Ball Z anime.")
    assert prompt.index("Goku lunges") < prompt.index("wide full-body shot")
    # Only mentioned characters injected
    assert "Goku (spiky golden blonde hair, torn orange gi)" in prompt
    assert "Frieza (glossy white biomechanical body, purple dome head)" in prompt
    assert "Vegeta" not in prompt
    # dramatic_split lighting resolved cleanly (no silent fallback)
    assert "split lighting" in prompt

    # Unknown lighting logs warning instead of silently falling back
    bad_shot = ChainedShot(prompt="test", lighting="nonexistent_glow")
    with caplog.at_level(logging.WARNING, logger="tpm_mlx.director_video"):
        bad_prompt = compose_chained_shot_prompt(bad_shot)
    assert "naturalistic diffused cinematic lighting" in bad_prompt
    assert any("nonexistent_glow" in rec.message for rec in caplog.records)


def test_director_explicit_anchor_overrides_continuity(tmp_path):
    anchor = tmp_path / "verified_clash.png"
    anchor.write_bytes(b"png")

    req = ChainedDirectorRequest(
        narrative_concept="Goku vs Frieza Clash",
        style_prefix="90s Dragon Ball Z anime",
        shots=[
            ChainedShot(prompt="Shot 1 Goku", duration_s=1.0, continuity_with_previous=False),
            ChainedShot(
                prompt="Shot 2 Goku punches Frieza",
                duration_s=1.0,
                continuity_with_previous=False,
                anchor_image_url=str(anchor),
            ),
        ],
    )

    captured_reqs = []

    def _fake_generate(v_req, task_id=None):
        captured_reqs.append(v_req)
        return VideoGenerationResponse(
            created=0,
            data=[VideoItem(video_url="/videos/fake_anchor_shot.mp4")],
            tpm_metrics=VideoMetrics(
                generation_time_s=1.0,
                fps_generated=16.0,
                total_frames=17,
                peak_memory_gb=11.2,
                resolution="640x368",
            ),
        )

    mock_eng = MagicMock()
    mock_eng.generate.side_effect = _fake_generate

    from tpm_mlx import state
    fake_mp4 = state.videos_dir / "fake_anchor_shot.mp4"
    fake_mp4.write_bytes(b"fake")

    pipeline = SceneDirectorPipeline()
    with patch("tpm_mlx.state.get_or_load_video_engine", return_value=mock_eng), \
         patch("subprocess.run", return_value=MagicMock(returncode=0)):
        res = asyncio.run(pipeline.execute_chained_sequence(req, task_id="chain_anchor_test"))

    assert res.status == "completed"
    assert captured_reqs[0].image_url is None
    assert captured_reqs[1].image_url == str(anchor)
    assert captured_reqs[1].prompt.startswith("90s Dragon Ball Z anime.")
    assert res.tpm_metrics.peak_memory_gb == 11.2

    if fake_mp4.exists():
        fake_mp4.unlink()

