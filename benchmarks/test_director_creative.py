"""Offline unit tests for the upgraded AI Video Director:
- Cleaned-up deterministic cinematography prose (camera angle, style, lighting, lens, soundscape)
- LLM/VLM Director treatment synthesis (T2V, duration-aware beats, temporary director_model eviction)
- Vision-grounded I2V Remix direction (VLM inspects Frame 0)
- Multi-shot LLM Storyboarder + deterministic 3-act fallback + auto_storyboard chaining
- FastAPI routes: /v1/video/director/plan, /v1/video/director/storyboard, /v1/video/remix
"""

from __future__ import annotations

import asyncio
import io
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from fastapi.testclient import TestClient
from PIL import Image
from pydantic import ValidationError

from tpm_mlx import state
from tpm_mlx.director_video import (
    CINEMA_ANGLES,
    CINEMA_STYLES,
    SceneDirectorPipeline,
    compose_chained_shot_prompt,
    distill_director_treatment,
    generate_storyboard,
    synthesize_director_treatment,
)
from tpm_mlx.schemas.video import (
    ChainedDirectorRequest,
    ChainedShot,
    CinematographyConfig,
    SceneDirectorRequest,
    StoryboardRequest,
    VideoGenerationResponse,
    VideoItem,
    VideoMetrics,
)
from tpm_mlx.server import app


def _make_png_bytes(width: int = 128, height: int = 72, color=(40, 110, 180)) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (width, height), color=color).save(buf, format="PNG")
    return buf.getvalue()


class _FakeTextEngine:
    def __init__(self, reply: str, backend: str = "llm", model_id: str = "mlx-community/fake-director"):
        self.reply = reply
        self.backend = backend
        self.model_id = model_id
        self.calls = []

    def generate_stream(self, prompt, **kwargs):
        self.calls.append({"prompt": prompt, "kwargs": kwargs})
        yield SimpleNamespace(text=self.reply)


# ---------------------------------------------------------------------------
# 1. Deterministic Cinematography Prose (No Buzzword Soup, Full Optics/Audio)
# ---------------------------------------------------------------------------

def test_deterministic_treatment_includes_full_cinematography_and_drops_boilerplate():
    cinema = CinematographyConfig(
        camera_motion="dolly_in",
        shot_scale="wide_shot",
        camera_angle="low_angle",
        lens="24mm_wide",
        lighting="volumetric_god_rays",
        speed="normal",
        visual_style="35mm_film",
        audio_mood="cinematic_score",
    )

    ltx_t = distill_director_treatment(
        "A red steam train crossing a stone viaduct over alpine pine valleys",
        cinema,
        target_model="dgrauet/ltx-2.5-mlx-q4",
        duration_s=5.0,
        native_audio=True,
    )
    # Lighting, lens, framing, angle, visual style, and soundscape all reach motion_prompt
    mp_low = ltx_t.motion_prompt.lower()
    assert "35mm celluloid film" in mp_low
    assert "wide full-body shot" in mp_low
    assert "low-angle upward" in mp_low
    assert "dolly push-in" in mp_low
    assert "24mm wide-angle" in mp_low
    assert "volumetric atmospheric god rays" in mp_low
    assert "orchestral film score" in mp_low
    assert ltx_t.soundscape is not None

    # No legacy buzzword soup
    for banned in ("masterpiece 8k", "impeccable facial anatomy", "hair flutter", "pacing: normal"):
        assert banned not in mp_low
        assert banned not in ltx_t.anchor_prompt.lower()

    # Wan2.2 should NOT include audio descriptions in motion_prompt
    wan_t = distill_director_treatment(
        "A red steam train crossing a stone viaduct",
        cinema,
        target_model="PocketAiHub/Wan2.2-T2V-A14B-MLX",
        native_audio=True,
    )
    assert "orchestral film score" not in wan_t.motion_prompt.lower()

    # I2V framing opens seamlessly from the reference frame
    i2v_t = distill_director_treatment(
        "Wind ripples across the wheat field as clouds drift overhead",
        cinema,
        target_model="dgrauet/ltx-2.5-mlx-q4",
        is_i2v=True,
    )
    assert "reference frame" in i2v_t.motion_prompt.lower()
    assert "low_angle" in CINEMA_ANGLES and "ghibli_anime" in CINEMA_STYLES


# ---------------------------------------------------------------------------
# 2. LLM Director Enhancement, Duration Beats, Custom Overrides, Temp Unload
# ---------------------------------------------------------------------------

def test_llm_director_enhancement_modes_and_duration_beats(monkeypatch):
    rich_prose = (
        "Sunlight rakes across wet cobblestones as a red vintage tram glides down a narrow Lisbon hill, "
        "framed in a wide shot from a low-angle perspective while the camera executes a smooth dolly push-in. "
        "Initially sparks crackle faintly along the overhead wire; a moment later pedestrians step aside "
        "beneath terracotta facades bathed in warm golden hour light. Ambient streetcar bells, metallic "
        "rail hum, and distant gulls weave naturally through the breezy coastal air."
    )
    fake_llm = _FakeTextEngine(reply=rich_prose, backend="llm", model_id="mlx-community/gemma-4-e4b-it-4bit")
    monkeypatch.setattr(state, "engine", fake_llm)

    # A. LTX-2.5 T2V (skip_anchor=True) with 7s duration (3 beats)
    req_ltx = SceneDirectorRequest(
        scene_prompt="A vintage tram rolling down a Lisbon hill at sunset",
        video_model="dgrauet/ltx-2.5-mlx-q4",
        num_frames=169,
        fps=24,
        skip_anchor=True,
        native_audio=True,
        enhance_prompt="auto",
    )
    t_ltx = asyncio.run(synthesize_director_treatment(req_ltx))
    assert t_ltx.enhanced_by_llm is True
    assert t_ltx.vision_grounded is False
    assert t_ltx.director_model == "mlx-community/gemma-4-e4b-it-4bit"
    assert "Lisbon hill" in t_ltx.motion_prompt
    assert "3 evolving chronological beats" in fake_llm.calls[0]["prompt"]

    # B. enhance_prompt="never" skips LLM completely
    fake_llm.calls.clear()
    req_off = req_ltx.model_copy(update={"enhance_prompt": "never"})
    t_off = asyncio.run(synthesize_director_treatment(req_off))
    assert t_off.enhanced_by_llm is False
    assert len(fake_llm.calls) == 0

    # C. Auto mode preserves already-detailed manual prompts (>=85 words)
    long_manual = " ".join(["cinematic detail"] * 50)
    req_long = req_ltx.model_copy(update={"scene_prompt": long_manual, "enhance_prompt": "auto"})
    t_long = asyncio.run(synthesize_director_treatment(req_long))
    assert t_long.enhanced_by_llm is False
    assert len(fake_llm.calls) == 0

    # D. Pre-edited custom_motion_prompt overrides without calling LLM
    req_custom = req_ltx.model_copy(update={"custom_motion_prompt": "My hand-crafted edited director prompt."})
    t_custom = asyncio.run(synthesize_director_treatment(req_custom))
    assert t_custom.motion_prompt == "My hand-crafted edited director prompt."
    assert len(fake_llm.calls) == 0

    # E. Two-stage JSON parsing (skip_anchor=False)
    json_reply = json.dumps({
        "scene_concept": "Golden tram descent through Lisbon",
        "anchor_prompt": "Still 35mm photograph of a red tram cresting a cobbled Lisbon hill in golden sunlight.",
        "motion_prompt": rich_prose,
        "soundscape": "Metallic rail hum, soft streetcar bell, and coastal breeze.",
    })
    fake_json_llm = _FakeTextEngine(reply=json_reply, backend="llm", model_id="mlx-community/qwen-director")
    monkeypatch.setattr(state, "engine", fake_json_llm)
    req_two = req_ltx.model_copy(update={"skip_anchor": False})
    t_two = asyncio.run(synthesize_director_treatment(req_two))
    assert t_two.enhanced_by_llm is True
    assert t_two.scene_concept == "Golden tram descent through Lisbon"
    assert "Still 35mm photograph" in t_two.anchor_prompt
    assert t_two.soundscape == "Metallic rail hum, soft streetcar bell, and coastal breeze."


def test_temporary_director_model_loads_and_evicts_cleanly(monkeypatch):
    monkeypatch.setattr(state, "engine", None)
    temp_llm = _FakeTextEngine(
        reply=(
            "Warm candlelight flickers across carved mahogany bookshelves as dust motes drift slowly "
            "through the quiet study in a medium shot captured from an eye-level angle with a gentle dolly push-in. "
            "Soft page rustles and distant rainfall against leaded glass fill the intimate room."
        ),
        model_id="mlx-community/gemma-4-e4b-it-4bit",
    )

    with patch("tpm_mlx.state.load_engine", new=AsyncMock(return_value=temp_llm)) as mock_load, \
         patch("tpm_mlx.state.unload_text_engine") as mock_unload, \
         patch("tpm_mlx.director_video.reclaim_metal_memory") as mock_reclaim:
        req = SceneDirectorRequest(
            scene_prompt="A cozy candlelit library during rain",
            video_model="dgrauet/ltx-2.5-mlx-q4",
            skip_anchor=True,
            director_model="mlx-community/gemma-4-e4b-it-4bit",
            enhance_prompt="always",
        )
        treatment = asyncio.run(synthesize_director_treatment(req))
        assert treatment.enhanced_by_llm is True
        mock_load.assert_awaited_once()
        assert mock_load.await_args.args == ("mlx-community/gemma-4-e4b-it-4bit",)
        assert "max_kv_size" in mock_load.await_args.kwargs
        mock_unload.assert_called_once()
        mock_reclaim.assert_called_once()


# ---------------------------------------------------------------------------
# 3. Vision-Grounded I2V Remix Direction (VLM inspects Frame 0)
# ---------------------------------------------------------------------------

def test_vision_grounded_remix_direction_passes_image_to_vlm(tmp_path, monkeypatch):
    images_root = tmp_path / "images"
    images_root.mkdir()
    monkeypatch.setattr(state, "images_dir", images_root)
    src = images_root / "portrait.png"
    src.write_bytes(_make_png_bytes(128, 128))

    vlm_prose = (
        "Starting directly from the portrait frame of the woman in a dark wool coat beneath soft overcast light, "
        "captured in a medium close-up from a front-facing angle as the camera holds steady with gentle breath-like drift. "
        "Initially raindrops begin landing softly on her shoulders; a moment later she turns her gaze toward the lens "
        "with a subtle smile as streetlights warm the wet pavement behind her, accompanied by gentle rain patter."
    )
    fake_vlm = _FakeTextEngine(reply=vlm_prose, backend="vlm", model_id="mlx-community/gemma-4-e4b-it-4bit")
    monkeypatch.setattr(state, "engine", fake_vlm)

    captured_vid_reqs = []
    mock_vid_engine = MagicMock()

    def _fake_vid_gen(v_req, task_id=None):
        captured_vid_reqs.append(v_req)
        return VideoGenerationResponse(
            created=1798000000,
            model=v_req.model,
            data=[VideoItem(video_url="/videos/remix_vlm.mp4")],
            tpm_metrics=VideoMetrics(
                generation_time_s=4.2,
                fps_generated=17.4,
                total_frames=v_req.num_frames,
                peak_memory_gb=14.0,
                resolution=f"{v_req.width}x{v_req.height}",
            ),
        )

    mock_vid_engine.generate.side_effect = _fake_vid_gen

    director = SceneDirectorPipeline()
    with patch("tpm_mlx.state.get_or_load_video_engine", new=AsyncMock(return_value=mock_vid_engine)):
        req = SceneDirectorRequest(
            scene_prompt="She turns toward the camera and smiles as gentle rain begins to fall",
            video_model="dgrauet/ltx-2.5-mlx-q4",
            anchor_image_url="/images/portrait.png",
            remix_mode="animate",
            num_frames=73,
            fps=24,
            enhance_prompt="auto",
        )
        resp = asyncio.run(director.execute_scene(req, task_id="vlm_remix_01"))

    assert resp.status == "completed"
    assert resp.director_treatment.enhanced_by_llm is True
    assert resp.director_treatment.vision_grounded is True
    assert len(fake_vlm.calls) == 1
    assert fake_vlm.calls[0]["kwargs"]["images"] == [str(src.resolve())]
    assert "FIRST-FRAME GROUNDING" in fake_vlm.calls[0]["prompt"]
    assert captured_vid_reqs[0].prompt == vlm_prose


# ---------------------------------------------------------------------------
# 4. Storyboarder (Deterministic Arc + LLM JSON Clamping + Auto-Storyboard Chain)
# ---------------------------------------------------------------------------

def test_storyboard_deterministic_and_llm_clamping(monkeypatch):
    monkeypatch.setattr(state, "engine", None)

    # A. Deterministic 3-act fallback
    sb_det = asyncio.run(
        generate_storyboard(
            StoryboardRequest(
                narrative_concept="A paper lantern drifting down a misty mountain river at dusk",
                num_shots=3,
                total_duration_s=15.0,
                enhance_prompt="auto",
            )
        )
    )
    assert sb_det.enhanced_by_llm is False
    assert len(sb_det.shots) == 3
    assert sb_det.shots[0].shot_scale == "wide_shot"
    assert sb_det.shots[1].shot_scale == "medium_shot"
    assert sb_det.shots[2].shot_scale == "close_up"
    assert sb_det.shots[0].continuity_with_previous is False
    assert sb_det.shots[1].continuity_with_previous is True

    # B. LLM JSON output with an invalid enum value gets safely clamped
    llm_sb_json = json.dumps({
        "style_prefix": "35mm poetic dusk cinema",
        "characters": {"Lantern": "hand-folded amber rice paper lantern with warm glowing core"},
        "shots": [
            {
                "prompt": "A glowing amber Lantern drifts into a misty pine gorge at twilight",
                "shot_scale": "extreme_wide_shot",
                "camera_angle": "high_angle",
                "camera_motion": "crane_down",
                "lighting": "golden_hour",
                "soundscape": "Soft river currents and distant crickets.",
                "duration_s": 5.0,
                "transition_to_next": "crossfade",
                "continuity_with_previous": False,
            },
            {
                "prompt": "The Lantern bobs gently past mossy boulders as water ripples reflect gold light",
                "shot_scale": "not_a_real_scale",
                "camera_angle": "bogus_angle",
                "camera_motion": "tracking_shot",
                "lighting": "volumetric_god_rays",
                "soundscape": "Gentle water lapping against wet stone.",
                "duration_s": 5.0,
                "transition_to_next": "dissolve",
                "continuity_with_previous": True,
            },
        ],
    })
    monkeypatch.setattr(state, "engine", _FakeTextEngine(reply=llm_sb_json, model_id="mlx-community/director-llm"))
    sb_llm = asyncio.run(
        generate_storyboard(
            StoryboardRequest(
                narrative_concept="A paper lantern drifting down a misty river",
                num_shots=2,
                total_duration_s=10.0,
                enhance_prompt="always",
            )
        )
    )
    assert sb_llm.enhanced_by_llm is True
    assert sb_llm.style_prefix == "35mm poetic dusk cinema"
    assert "Lantern" in sb_llm.characters
    assert len(sb_llm.shots) == 2
    assert sb_llm.shots[1].shot_scale == "medium_shot"  # clamped safely
    assert sb_llm.shots[1].camera_angle == "eye_level"  # clamped safely

    # Verify compose_chained_shot_prompt includes camera_angle & soundscape
    composed = compose_chained_shot_prompt(
        sb_llm.shots[0], style_prefix=sb_llm.style_prefix, characters=sb_llm.characters
    )
    assert "35mm poetic dusk cinema" in composed
    assert "high-angle downward" in composed
    assert "Soft river currents" in composed


def test_chained_director_auto_storyboard_validation_and_execution(tmp_path, monkeypatch):
    monkeypatch.setattr(state, "engine", None)
    monkeypatch.setattr(state, "videos_dir", tmp_path / "videos")
    monkeypatch.setattr(state, "images_dir", tmp_path / "images")
    state.videos_dir.mkdir()
    state.images_dir.mkdir()

    # Without shots and auto_storyboard=False -> ValidationError
    with pytest.raises(ValidationError):
        ChainedDirectorRequest(narrative_concept="Missing shots", auto_storyboard=False)

    # With auto_storyboard=True -> valid without shots
    req = ChainedDirectorRequest(
        narrative_concept="A lone lighthouse weathering an Atlantic gale",
        auto_storyboard=True,
        num_shots=2,
        total_duration_s=8.0,
        fps=16,
        enhance_prompt="never",
    )

    mock_vid_engine = MagicMock()
    call_idx = {"n": 0}

    def _fake_shot_gen(v_req, task_id=None):
        call_idx["n"] += 1
        mp4 = state.videos_dir / f"shot_{call_idx['n']}.mp4"
        mp4.write_bytes(b"fake_mp4")
        return VideoGenerationResponse(
            created=1798000000,
            model=v_req.model,
            data=[VideoItem(video_url=f"/videos/{mp4.name}")],
            tpm_metrics=VideoMetrics(
                generation_time_s=1.0,
                fps_generated=16.0,
                total_frames=v_req.num_frames,
                peak_memory_gb=8.0,
                resolution="640x368",
            ),
        )

    mock_vid_engine.generate.side_effect = _fake_shot_gen

    director = SceneDirectorPipeline()
    with patch("tpm_mlx.state.get_or_load_video_engine", new=AsyncMock(return_value=mock_vid_engine)), \
         patch("tpm_mlx.director_video.subprocess.run") as mock_sub, \
         patch("tpm_mlx.director_video.stitch_sequence_with_transitions") as mock_stitch:
        resp = asyncio.run(director.execute_chained_sequence(req, task_id="auto_sb_chain_01"))

    assert resp.status == "completed"
    assert len(resp.shots) == 2
    mock_stitch.assert_called_once()
    assert mock_sub.called


# ---------------------------------------------------------------------------
# 5. FastAPI Endpoints: /director/plan (VLM), /director/storyboard, /remix
# ---------------------------------------------------------------------------

def test_director_plan_and_storyboard_api_endpoints(tmp_path, monkeypatch):
    images_root = tmp_path / "images"
    images_root.mkdir()
    monkeypatch.setattr(state, "images_dir", images_root)
    src = images_root / "plan_frame.png"
    src.write_bytes(_make_png_bytes(128, 72))

    fake_vlm = _FakeTextEngine(
        reply=(
            "Starting from the misty harbor frame, fishing trawlers bob gently as amber dawn light "
            "breaks over low clouds in a wide shot with a slow pan right, accompanied by lapping water and gulls."
        ),
        backend="vlm",
        model_id="mlx-community/gemma-4-e4b-it-4bit",
    )
    monkeypatch.setattr(state, "engine", fake_vlm)

    client = TestClient(app)

    # 1. /v1/video/director/plan with anchor_image_url -> vision_grounded=True
    r_plan = client.post(
        "/v1/video/director/plan",
        json={
            "scene_prompt": "Dawn breaks slowly across the harbor",
            "video_model": "dgrauet/ltx-2.5-mlx-q4",
            "anchor_image_url": "/images/plan_frame.png",
            "num_frames": 121,
            "fps": 24,
            "enhance_prompt": "auto",
        },
    )
    assert r_plan.status_code == 200
    body = r_plan.json()
    assert body["enhanced_by_llm"] is True
    assert body["vision_grounded"] is True
    assert "fishing trawlers" in body["motion_prompt"]

    # 2. /v1/video/director/plan with missing anchor_image_url -> 404
    r_404 = client.post(
        "/v1/video/director/plan",
        json={"scene_prompt": "Test", "anchor_image_url": "/images/does_not_exist.png"},
    )
    assert r_404.status_code == 404

    # 3. /v1/video/director/storyboard (deterministic fallback with enhance_prompt='never')
    r_sb = client.post(
        "/v1/video/director/storyboard",
        json={
            "narrative_concept": "A street musician warming up before a rainy night concert",
            "num_shots": 3,
            "total_duration_s": 12.0,
            "enhance_prompt": "never",
        },
    )
    assert r_sb.status_code == 200
    sb_body = r_sb.json()
    assert len(sb_body["shots"]) == 3
    assert sb_body["enhanced_by_llm"] is False
    assert sb_body["total_duration_s"] == pytest.approx(12.0, abs=0.5)


def test_auto_cinematography_and_smart_remix_mode():
    from tpm_mlx.director_video import _resolve_remix_mode

    cinema = CinematographyConfig(
        camera_motion="auto",
        shot_scale="auto",
        camera_angle="auto",
        lighting="auto",
        lens="35mm_anamorphic",
    )
    dragon_prompt = "make the dragon fly in a clear blue sky with backdrop of meadows"
    tr = distill_director_treatment(
        dragon_prompt,
        cinema,
        target_model="dgrauet/ltx-2.5-mlx-q4",
        duration_s=5.0,
        native_audio=True,
        is_i2v=True,
    )
    # Must NOT force waist-up golden-hour orbit_360
    assert "orbit" not in tr.camera_trajectory.lower()
    assert "waist-up" not in tr.optical_framing.lower()
    assert "golden hour" not in tr.lighting_setup.lower()
    assert "wide_shot" in tr.scene_concept
    assert "tracking_shot" in tr.scene_concept

    # Smart remix mode detection
    assert _resolve_remix_mode("auto", dragon_prompt) == "edit_then_animate"
    assert _resolve_remix_mode("auto", "subtle breathing and gentle head turn") == "animate"
    assert _resolve_remix_mode("animate", dragon_prompt) == "animate"
    assert _resolve_remix_mode("guide", dragon_prompt) == "guide"


def test_director_autoloads_standby_vlm_and_evicts(monkeypatch):
    monkeypatch.setattr(state, "engine", None)
    monkeypatch.setenv("TPM_STANDBY_MODEL", "mlx-community/gemma-4-e4b-it-4bit")

    fake_vlm = _FakeTextEngine(
        reply=(
            "A metallic dragon snaps its wings wide and climbs swiftly through crisp cobalt sky above rolling green meadows, "
            "sunlight glinting sharply across dark iron scales while the camera tracks smoothly alongside from a heroic low angle "
            "as wind rushes loudly across its membranes."
        ),
        backend="vlm",
        model_id="mlx-community/gemma-4-e4b-it-4bit",
    )
    loaded = []
    evicted = []

    async def _fake_load(model_id, max_kv_size=16384):
        loaded.append((model_id, max_kv_size))
        return fake_vlm

    def _fake_unload():
        evicted.append(True)

    req = SceneDirectorRequest(
        scene_prompt="make the dragon fly in a clear blue sky with backdrop of meadows",
        video_model="dgrauet/ltx-2.5-mlx-q4",
        cinematography=CinematographyConfig(camera_motion="auto", shot_scale="auto", camera_angle="auto", lighting="auto"),
        num_frames=121,
        fps=24,
        skip_anchor=True,
        enhance_prompt="auto",
    )
    with patch("tpm_mlx.state.load_engine", side_effect=_fake_load), \
         patch("tpm_mlx.state.unload_text_engine", side_effect=_fake_unload), \
         patch("tpm_mlx.director_video.reclaim_metal_memory"):
        tr = asyncio.run(synthesize_director_treatment(req, evict_temp_llm=True))

    assert loaded == [("mlx-community/gemma-4-e4b-it-4bit", state.default_max_kv_size)]
    assert evicted == [True]
    assert tr.enhanced_by_llm is True
    assert tr.scene_concept.startswith("AI Directed:")
    assert tr.camera_trajectory == "Auto (AI Director's Choice)"
    assert tr.lighting_setup == "Auto (AI Director's Choice)"


def test_director_preserves_video_peak_ram_and_model(tmp_path, monkeypatch):
    monkeypatch.setattr(state, "engine", None)
    monkeypatch.delenv("TPM_STANDBY_MODEL", raising=False)
    monkeypatch.delenv("TPM_DIRECTOR_MODEL", raising=False)
    monkeypatch.setattr(state, "videos_dir", tmp_path / "videos")
    state.videos_dir.mkdir()
    mp4 = state.videos_dir / "out.mp4"
    mp4.write_bytes(b"fake_mp4")

    mock_vid_engine = MagicMock()
    mock_vid_engine.generate.return_value = VideoGenerationResponse(
        created=1798000000,
        model="dgrauet/ltx-2.5-mlx-q4",
        data=[VideoItem(video_url="/videos/out.mp4")],
        tpm_metrics=VideoMetrics(
            generation_time_s=42.0,
            fps_generated=2.8,
            total_frames=121,
            peak_memory_gb=29.17,
            resolution="960x960",
            model="dgrauet/ltx-2.5-mlx-q4",
        ),
    )

    director = SceneDirectorPipeline()
    req = SceneDirectorRequest(
        scene_prompt="A calm ocean wave rolling at sunrise",
        video_model="dgrauet/ltx-2.5-mlx-q4",
        num_frames=121,
        fps=24,
        skip_anchor=True,
        enhance_prompt="never",
    )
    with patch("tpm_mlx.state.get_or_load_video_engine", new=AsyncMock(return_value=mock_vid_engine)), \
         patch("tpm_mlx.director_video.get_active_memory_gb", return_value=0.0):
        resp = asyncio.run(director.execute_scene(req, task_id="peak_ram_test"))

    assert resp.status == "completed"
    assert resp.tpm_metrics is not None
    assert resp.tpm_metrics.peak_memory_gb == pytest.approx(29.17)
    assert resp.tpm_metrics.model == "dgrauet/ltx-2.5-mlx-q4"
