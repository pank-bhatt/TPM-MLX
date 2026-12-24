# Copyright © 2026 TPM-MLX Authors. All rights reserved.
# Licensed under the MIT License.

"""Unit and integration tests for AI Video Director, Cinematographer, and 4-bit Wan/Phantom-Wan."""

import os
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch
import pytest
import mlx.core as mx
from fastapi.testclient import TestClient

from tpm_mlx.schemas.video import (
    CinematographyConfig,
    DirectorTreatment,
    SceneDirectorRequest,
    SceneDirectorResponse,
    VideoGenerationRequest,
    VideoGenerationResponse,
    VideoItem,
    VideoMetrics,
)
from tpm_mlx.director_video import (
    distill_director_treatment,
    SceneDirectorPipeline,
    SCENE_REGISTRY,
    CINEMA_TRAJECTORIES,
    CINEMA_FRAMINGS,
    CINEMA_LIGHTING,
)
from tpm_mlx.diffusion_video.wan_dit import Wan21Pipeline, quant_predicate
from tpm_mlx.server import app
from tpm_mlx import state


def test_cinematography_presets():
    """Validates the cinematography trajectory, optics, and lighting presets."""
    assert "orbit_360" in CINEMA_TRAJECTORIES
    assert "dolly_in" in CINEMA_TRAJECTORIES
    assert "medium_shot" in CINEMA_FRAMINGS
    assert "golden_hour" in CINEMA_LIGHTING
    assert "360-degree orbital" in CINEMA_TRAJECTORIES["orbit_360"]


def test_director_treatment_synthesis():
    """Validates prompt decomposition into 2D composition anchor and kinematic motion prompts."""
    cinema = CinematographyConfig(
        camera_motion="orbit_360",
        shot_scale="medium_shot",
        lens="35mm_anamorphic",
        lighting="golden_hour",
        speed="dynamic",
    )
    prompt = "Goku powering up to Super Saiyan on a rocky crag"
    treatment = distill_director_treatment(prompt, cinema)

    assert isinstance(treatment, DirectorTreatment)
    assert "Goku powering up to Super Saiyan" in treatment.anchor_prompt
    assert "35mm anamorphic" in treatment.anchor_prompt
    assert "golden hour" in treatment.anchor_prompt
    assert "360-degree orbital" in treatment.motion_prompt
    assert "fluid dynamic physical motion" in treatment.motion_prompt.lower()
    assert treatment.camera_trajectory == CINEMA_TRAJECTORIES["orbit_360"]


def test_multi_shot_continuity_context():
    """Validates persistent character appearance across multi-shot sequences."""
    parent_ctx = {
        "shot_id": "shot_prev_001",
        "character_desc": "blonde spiky hair, orange dogi, battle-damaged blue undershirt",
    }
    cinema = CinematographyConfig(camera_motion="close_up", shot_scale="close_up")
    prompt = "Goku clenching his fists with intense focus"
    treatment = distill_director_treatment(prompt, cinema, parent_shot_context=parent_ctx)

    assert "maintaining identical character appearance: blonde spiky hair" in treatment.anchor_prompt
    assert "shot_prev_001" in treatment.continuity_notes


def test_quant_predicate():
    """Validates 4-bit quantization predicate correctly skips precision-sensitive layers."""
    import mlx.nn as nn
    lin_layer = nn.Linear(1536, 1536)

    # Skipped projections
    assert not quant_predicate("patch_embedding_proj", lin_layer)
    assert not quant_predicate("text_embedding.0", lin_layer)
    assert not quant_predicate("time_embedding.0", lin_layer)
    assert not quant_predicate("head.head", lin_layer)

    # Quantized projections
    assert quant_predicate("blocks.0.self_attn.q", lin_layer)
    assert quant_predicate("blocks.5.ffn.fc1", lin_layer)


def test_scene_director_mock_pipeline():
    """Validates two-stage cascade execution with sequential memory barriers."""
    import asyncio
    pipeline = SceneDirectorPipeline()

    mock_img_engine = MagicMock()
    mock_vid_engine = MagicMock()

    # Stage 1: mock image generator
    def mock_gen_image(**kwargs):
        p = Path(kwargs["output_path"])
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(b"mock_png_bytes")
        return p

    mock_img_engine.generate.side_effect = mock_gen_image

    # Stage 2: mock video generator
    mock_vid_response = VideoGenerationResponse(
        created=1795000000,
        data=[VideoItem(video_url="/videos/mock_scene.mp4")],
        tpm_metrics=VideoMetrics(
            generation_time_s=12.5,
            fps_generated=6.48,
            total_frames=81,
            peak_memory_gb=3.2,
            resolution="832x480",
        ),
    )
    mock_vid_engine.generate.return_value = mock_vid_response

    with patch("tpm_mlx.state.get_or_load_image_engine", new=AsyncMock(return_value=mock_img_engine)), \
         patch("tpm_mlx.state.get_or_load_video_engine", new=AsyncMock(return_value=mock_vid_engine)), \
         patch("tpm_mlx.state.unload_image_engine") as mock_unload:

        req = SceneDirectorRequest(
            scene_prompt="A majestic lion on a savanna cliff at sunrise",
            cinematography=CinematographyConfig(camera_motion="dolly_in"),
            num_frames=81,
            fps=16,
        )

        resp = asyncio.run(pipeline.execute_scene(req, task_id="test_shot_101"))

        assert resp.status == "completed"
        assert resp.stage == "completed"
        assert resp.anchor_image_url.startswith("/images/anchor_test_shot_101.png")
        assert resp.video_url == "/videos/mock_scene.mp4"
        assert resp.tpm_metrics.total_frames == 81

        # Memory Barrier Check: Verify Image Engine was unloaded before Video Stage
        mock_unload.assert_called_once()
        assert "test_shot_101" in SCENE_REGISTRY


def test_director_api_endpoints():
    """Validates FastAPI routes for Scene Director plan, async scene, and task polling."""
    client = TestClient(app)

    # 1. Test POST /v1/video/director/plan
    plan_resp = client.post(
        "/v1/video/director/plan",
        json={
            "scene_prompt": "A futuristic hovercar zooming through neon city streets",
            "cinematography": {"camera_motion": "tracking_shot", "lighting": "cyberpunk_neon"},
        },
    )
    assert plan_resp.status_code == 200
    plan_data = plan_resp.json()
    assert "anchor_prompt" in plan_data
    assert "motion_prompt" in plan_data
    assert "neon" in plan_data["anchor_prompt"].lower()

    # 2. Test POST /v1/video/director/scene?async=true (mocked so bare pytest never runs real video inference)
    async def _fake_execute_scene(req, task_id=None, progress_cb=None):
        return SceneDirectorResponse(
            created=1795000000,
            task_id=task_id or "task_scene_mock",
            status="completed",
            stage="completed",
            director_treatment=DirectorTreatment(**plan_data),
            video_url="/videos/mock_scene.mp4",
            progress=1.0,
        )

    with patch("tpm_mlx.routes.video.DIRECTOR_PIPELINE.execute_scene", new=_fake_execute_scene):
        async_resp = client.post(
            "/v1/video/director/scene?async=true",
            json={
                "scene_prompt": "A waterfall pouring into a misty mountain basin",
                "cinematography": {"camera_motion": "tilt_down"},
                "num_frames": 81,
            },
        )
        assert async_resp.status_code == 202
        async_data = async_resp.json()
        task_id = async_data["task_id"]
        assert task_id.startswith("task_scene_")
        assert async_data["status"] == "processing"

        # 3. Test GET /v1/video/director/tasks/{task_id}
        task_poll = client.get(f"/v1/video/director/tasks/{task_id}")
        assert task_poll.status_code == 200
        task_data = task_poll.json()
        assert task_data["task_id"] == task_id

        # 4. Test GET /v1/video/director/tasks
        list_resp = client.get("/v1/video/director/tasks")
        assert list_resp.status_code == 200
        assert len(list_resp.json()) >= 1


def test_chained_director_sequence_and_api():
    """Validates multi-shot continuous video chaining (10–20s) and API routes."""
    import asyncio
    import tempfile
    from tpm_mlx.schemas.video import (
        ChainedDirectorRequest,
        ChainedShot,
        ChainedDirectorResponse,
    )

    req = ChainedDirectorRequest(
        narrative_concept="Son Goku Transformation",
        shots=[
            ChainedShot(prompt="Goku powers up with golden aura", duration_s=5.0, camera_motion="dolly_in"),
            ChainedShot(prompt="Goku unleashes energy blast", duration_s=5.0, camera_motion="orbit_360"),
        ],
        resolution="preview",
        fps=16,
    )
    assert len(req.shots) == 2
    assert req.shots[0].duration_s == 5.0
    assert req.shots[1].camera_motion == "orbit_360"

    # Mock video engine and ffmpeg for multi-shot generation
    mock_vid_engine = MagicMock()
    dummy_resp = VideoGenerationResponse(
        created=1795000000,
        data=[VideoItem(video_url="/videos/mock_shot.mp4")],
        tpm_metrics=VideoMetrics(
            generation_time_s=10.0,
            fps_generated=8.1,
            total_frames=81,
            peak_memory_gb=9.2,
            resolution="640x368",
        ),
    )
    mock_vid_engine.generate.return_value = dummy_resp

    pipeline = SceneDirectorPipeline()

    with patch("tpm_mlx.state.get_or_load_video_engine", return_value=mock_vid_engine), \
         patch("subprocess.run") as mock_sub:
        # Create mock video file so ffmpeg tail extraction logic passes
        mock_mp4 = state.videos_dir / "mock_shot.mp4"
        mock_mp4.parent.mkdir(parents=True, exist_ok=True)
        mock_mp4.write_bytes(b"dummy_mp4_bytes")

        mock_sub.return_value = MagicMock(returncode=0)

        loop = asyncio.new_event_loop()
        res = loop.run_until_complete(pipeline.execute_chained_sequence(req, task_id="chain_test_01"))

        assert isinstance(res, ChainedDirectorResponse)
        assert res.status == "completed"
        assert res.total_frames == 162  # 81 + 81
        assert res.total_duration_s == 10.12  # 162 / 16
        assert len(res.shots) == 2
        assert res.master_video_url.startswith("/videos/master_")
        assert mock_vid_engine.generate.call_count == 2
        if mock_mp4.exists():
            mock_mp4.unlink()

    # Test API endpoint (patch route-level DIRECTOR_PIPELINE singleton)
    client = TestClient(app)
    with patch("tpm_mlx.routes.video.DIRECTOR_PIPELINE.execute_chained_sequence", new=AsyncMock(return_value=res)), \
         patch("tpm_mlx.state._check_memory_admission"):
        async_post = client.post(
            "/v1/video/director/chain?async=true",
            json={
                "narrative_concept": "Continuous Anime Battle Sequence",
                "shots": [
                    {"prompt": "Shot 1 opening", "duration_s": 5.0},
                    {"prompt": "Shot 2 climax", "duration_s": 5.0},
                ],
            },
        )
        assert async_post.status_code == 202
        chain_task_id = async_post.json()["task_id"]
        assert chain_task_id.startswith("task_chain_")

        poll_resp = client.get(f"/v1/video/director/chain/{chain_task_id}")
        assert poll_resp.status_code == 200
        assert poll_resp.json()["status"] in ("processing", "completed")


def test_transition_preview_endpoint(tmp_path):
    """Validates fast rendering of transition previews between clips or images."""
    client = TestClient(app)
    pipeline = SceneDirectorPipeline()

    img1 = tmp_path / "img1.png"
    img2 = tmp_path / "img2.png"
    # Create simple dummy PNG files
    from PIL import Image
    Image.new("RGB", (64, 64), color="red").save(img1)
    Image.new("RGB", (64, 64), color="blue").save(img2)

    res = client.post(
        "/v1/video/director/preview_transition",
        json={
            "clip_a": str(img1),
            "clip_b": str(img2),
            "transition": "fadewhite",
            "duration_s": 0.5,
            "fps": 16,
            "resolution": "640x368",
        },
    )
    assert res.status_code == 200
    data = res.json()
    assert data["preview_url"].startswith("/videos/preview_trans_")
    assert data["transition"] == "fadewhite"
    assert data["duration_s"] > 0
    assert data["rendering_time_ms"] > 0


def test_director_audio_before_and_after_and_endpoint(tmp_path):
    """Validates align_frames_to_audio, timing='before'/'after' orchestration, and /director/add_audio."""
    import asyncio
    import numpy as np
    import soundfile as sf
    import subprocess
    from tpm_mlx.director_video import align_frames_to_audio, mux_audio_into_video, get_video_duration
    from tpm_mlx.schemas.video import AudioTrackConfig

    # 1. Temporal stride alignment (4n + 1)
    assert align_frames_to_audio(3.0, fps=16) == 49
    assert align_frames_to_audio(3.25, fps=16) == 53
    assert align_frames_to_audio(0.1, fps=16) == 5

    # 2. Real tiny synthetic MP4 + WAV mux test (lossless -c:v copy + AAC)
    tiny_mp4 = tmp_path / "tiny.mp4"
    tiny_wav = tmp_path / "tiny.wav"
    out_mp4 = tmp_path / "out_av.mp4"
    subprocess.run(
        [
            "ffmpeg", "-y", "-loglevel", "error",
            "-f", "lavfi", "-i", "color=c=blue:s=160x160:d=1.0:r=16",
            "-c:v", "libx264", "-pix_fmt", "yuv420p", str(tiny_mp4),
        ],
        check=True,
    )
    t = np.linspace(0, 0.8, int(16000 * 0.8), endpoint=False)
    tone = (0.2 * np.sin(2 * np.pi * 440 * t)).astype(np.float32)
    sf.write(str(tiny_wav), tone, 16000, format="WAV", subtype="PCM_16")

    mux_audio_into_video(tiny_mp4, tiny_wav, out_mp4, volume=1.0, fade_out_s=0.1)
    assert out_mp4.exists() and out_mp4.stat().st_size > 0
    probe = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "a:0", "-show_entries", "stream=codec_name", "-of", "default=nw=1:nk=1", str(out_mp4)],
        stdout=subprocess.PIPE, text=True, check=True,
    )
    assert probe.stdout.strip() == "aac"
    assert abs(get_video_duration(out_mp4) - get_video_duration(tiny_mp4)) < 0.15

    # 3. API endpoint /v1/video/director/add_audio with mode="file"
    client = TestClient(app)
    resp = client.post(
        "/v1/video/director/add_audio",
        json={
            "video_path": str(tiny_mp4),
            "audio_config": {"mode": "file", "audio_path": str(tiny_wav), "fade_out_s": 0.1},
            "output_name": "test_add_audio_unit",
        },
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["output_video_url"] == "/videos/test_add_audio_unit.mp4"
    assert body["mode"] == "file"
    created_mp4 = state.videos_dir / "test_add_audio_unit.mp4"
    assert created_mp4.exists()
    created_mp4.unlink()

    # 4. Missing file -> 404, missing text for TTS -> 422
    miss = client.post(
        "/v1/video/director/add_audio",
        json={"video_path": str(tmp_path / "does_not_exist.mp4"), "audio_config": {"mode": "file", "audio_path": str(tiny_wav)}},
    )
    assert miss.status_code == 404
    bad_tts = client.post(
        "/v1/video/director/add_audio",
        json={"video_path": str(tiny_mp4), "audio_config": {"mode": "tts", "text": ""}},
    )
    assert bad_tts.status_code == 422

    # 5. SceneDirector timing='before' with fit_video_to_audio=True
    mock_img = MagicMock()
    mock_img.generate.side_effect = lambda **kw: Path(kw["output_path"]).write_bytes(b"png")
    mock_vid = MagicMock()
    mock_vid.generate.side_effect = lambda v_req, task_id=None: (
        (state.videos_dir / "mock_av_scene.mp4").write_bytes(tiny_mp4.read_bytes()) and None
    ) or VideoGenerationResponse(
        created=0,
        data=[VideoItem(video_url="/videos/mock_av_scene.mp4")],
        tpm_metrics=VideoMetrics(generation_time_s=1.0, fps_generated=16.0, total_frames=v_req.num_frames, peak_memory_gb=4.0, resolution="160x160"),
    )

    pipeline = SceneDirectorPipeline()
    call_order = []

    async def _fake_synth(cfg, target_duration_s, out_wav):
        call_order.append("audio")
        out_wav.write_bytes(tiny_wav.read_bytes())
        return out_wav, 2.0  # -> 2.0 * 16 = 32 -> 33 (4*8+1)

    with patch("tpm_mlx.director_video.synthesize_director_audio", new=_fake_synth), \
         patch("tpm_mlx.state.get_or_load_image_engine", new=AsyncMock(return_value=mock_img)), \
         patch("tpm_mlx.state.get_or_load_video_engine", new=AsyncMock(side_effect=lambda *a: call_order.append("video") or mock_vid)), \
         patch("tpm_mlx.state.unload_image_engine"):
        req = SceneDirectorRequest(
            scene_prompt="Alpine train",
            num_frames=49,
            fps=16,
            width=160,
            height=160,
            audio_config=AudioTrackConfig(mode="tts", timing="before", text="Hello", fit_video_to_audio=True),
        )
        res = asyncio.run(pipeline.execute_scene(req, task_id="av_before_test"))

    assert call_order == ["audio", "video"]
    assert res.has_audio is True
    assert res.video_url == "/videos/av_mock_av_scene.mp4"
    assert res.tpm_metrics.total_frames == 33
    for p in [state.videos_dir / "mock_av_scene.mp4", state.videos_dir / "av_mock_av_scene.mp4", state.audio_dir / "director_av_before_test.wav"]:
        if p.exists():
            p.unlink()


def test_evocative_audio_copy_and_exaggeration_forwarding(tmp_path):
    """Validates word-budget calculation, non-literal LLM copy writing, and TTS exaggeration forwarding."""
    import asyncio
    import numpy as np
    from tpm_mlx.director_video import (
        estimate_word_budget,
        synthesize_director_audio,
        write_evocative_audio_copy,
    )
    from tpm_mlx.schemas.video import AudioTrackConfig

    assert estimate_word_budget(3.25) == 6
    assert estimate_word_budget(1.0) == 3
    assert estimate_word_budget(10.0) == 20

    mock_llm = MagicMock()
    mock_llm.generate_stream.return_value = iter(['"Some things are never meant to stay folded in stillness tonight."'])

    with patch.object(state, "engine", mock_llm):
        line = asyncio.run(
            write_evocative_audio_copy(
                scene_context="Glowing origami phoenix rising from desk",
                duration_s=3.25,
                style="poetic",
                mode="tts",
            )
        )
    # Quotes stripped and strictly capped to 6 words for 3.25s
    assert not line.startswith('"')
    assert len(line.split()) <= 6
    sent_prompt = mock_llm.generate_stream.call_args.args[0]
    assert "NEVER literally describe" in sent_prompt

    # Verify exaggeration is forwarded to TTS engine
    captured_tts_kwargs = {}
    mock_tts = MagicMock()

    def _fake_synth(**kwargs):
        captured_tts_kwargs.update(kwargs)
        return np.zeros((2400,), dtype=np.float32), 24000, 10.0

    mock_tts.synthesize.side_effect = _fake_synth
    out_wav = tmp_path / "exag_test.wav"
    cfg = AudioTrackConfig(
        mode="tts",
        text="Evening arrives slowly.",
        exaggeration=0.45,
    )
    with patch("tpm_mlx.state.get_or_load_tts_engine", new=AsyncMock(return_value=mock_tts)), \
         patch("tpm_mlx.state.unload_tts_engine"):
        asyncio.run(synthesize_director_audio(cfg, target_duration_s=3.25, out_wav=out_wav))

    assert captured_tts_kwargs["exaggeration"] == 0.45
    assert captured_tts_kwargs["text"] == "Evening arrives slowly."


