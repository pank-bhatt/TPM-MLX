"""Offline unit tests for Image-to-Video Remix support (image_io, LTX2Pipeline, Director, API)."""

from __future__ import annotations

import asyncio
import base64
import io
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from fastapi.testclient import TestClient
from PIL import Image

from tpm_mlx import state
from tpm_mlx.diffusion_video.image_io import (
    MAX_REMIX_IMAGE_BYTES,
    compute_auto_aspect_size,
    resolve_input_image_path,
    save_uploaded_remix_image,
)
from tpm_mlx.diffusion_video.ltx2_pipeline import LTX2Pipeline
from tpm_mlx.director_video import SceneDirectorPipeline
from tpm_mlx.schemas.video import (
    DirectorTreatment,
    SceneDirectorRequest,
    SceneDirectorResponse,
    VideoGenerationResponse,
    VideoItem,
    VideoMetrics,
)
from tpm_mlx.server import app


def _make_png_bytes(width: int = 128, height: int = 128, color=(220, 120, 60)) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (width, height), color=color).save(buf, format="PNG")
    return buf.getvalue()


def _make_data_uri(width: int = 128, height: int = 128) -> str:
    b64 = base64.b64encode(_make_png_bytes(width, height)).decode("ascii")
    return f"data:image/png;base64,{b64}"


def _make_exif_rotated_jpeg(path: Path, width: int = 200, height: int = 100) -> Path:
    """Creates a landscape pixel JPEG with EXIF Orientation=6 (90° CW -> displayed portrait)."""
    img = Image.new("RGB", (width, height), color=(50, 100, 200))
    exif = img.getexif()
    exif[0x0112] = 6  # Orientation: Rotate 90 CW
    img.save(path, format="JPEG", exif=exif.tobytes())
    return path


def test_resolve_input_image_path_formats_and_guards(tmp_path, monkeypatch):
    images_root = tmp_path / "images"
    images_root.mkdir()
    monkeypatch.setattr(state, "images_dir", images_root)

    # 1. Server-relative /images/... URL
    sample = images_root / "sample.png"
    sample.write_bytes(_make_png_bytes(160, 90))
    resolved, public_url = resolve_input_image_path("/images/sample.png")
    assert resolved == sample.resolve()
    assert public_url == "/images/sample.png"

    # 2. Localhost URL pointing at /images/...
    resolved_loc, pub_loc = resolve_input_image_path("http://127.0.0.1:2505/images/sample.png")
    assert resolved_loc == sample.resolve()
    assert pub_loc == "/images/sample.png"

    # 3. Base64 data URI decode + save under uploads/
    uri = _make_data_uri(64, 64)
    resolved_b64, pub_b64 = resolve_input_image_path(uri)
    assert resolved_b64.exists()
    assert resolved_b64.parent == (images_root / "uploads").resolve()
    assert pub_b64 is not None and pub_b64.startswith("/images/uploads/remix_")

    # 4. Path traversal rejected
    with pytest.raises(ValueError, match="traversal"):
        resolve_input_image_path("/images/../../etc/passwd")

    # 5. Remote non-local URL rejected
    with pytest.raises(ValueError, match="Remote image URLs"):
        resolve_input_image_path("https://example.com/photo.png")

    # 6. Corrupt data URI rejected
    with pytest.raises(ValueError):
        resolve_input_image_path("data:image/png;base64,not_valid_image_bytes!!!")

    # 7. Missing /images/... file raises FileNotFoundError
    with pytest.raises(FileNotFoundError):
        resolve_input_image_path("/images/does_not_exist.png")

    # 8. Oversized upload rejected
    with pytest.raises(ValueError, match="maximum allowed size"):
        save_uploaded_remix_image("huge.png", b"0" * (MAX_REMIX_IMAGE_BYTES + 1))

    # 9. Empty upload rejected
    with pytest.raises(ValueError, match="empty"):
        save_uploaded_remix_image("empty.png", b"")


def test_compute_auto_aspect_size_orientations_and_exif(tmp_path):
    portrait = tmp_path / "portrait.png"
    portrait.write_bytes(_make_png_bytes(1080, 1920))
    w, h = compute_auto_aspect_size(portrait, 1280, 704, divisor=64)
    assert h > w
    assert w % 64 == 0 and h % 64 == 0
    assert (w, h) == (704, 1280)

    landscape = tmp_path / "landscape.png"
    landscape.write_bytes(_make_png_bytes(1920, 1080))
    w, h = compute_auto_aspect_size(landscape, 1280, 704, divisor=64)
    assert w > h
    assert w % 64 == 0 and h % 64 == 0
    assert (w, h) == (1280, 704)

    square = tmp_path / "square.png"
    square.write_bytes(_make_png_bytes(1024, 1024))
    w, h = compute_auto_aspect_size(square, 1280, 704, divisor=64)
    assert w == h
    assert w % 64 == 0
    assert (w, h) == (960, 960)

    # EXIF-rotated phone JPEG (pixel 200x100 rotated 90° CW -> displayed portrait 100x200)
    exif_jpg = _make_exif_rotated_jpeg(tmp_path / "exif_portrait.jpg", 200, 100)
    w, h = compute_auto_aspect_size(exif_jpg, 1280, 704, divisor=64)
    assert h > w
    assert w % 64 == 0 and h % 64 == 0


def test_ltx25_forwards_binding_and_strength_including_extend(tmp_path, monkeypatch):
    images_root = tmp_path / "images"
    images_root.mkdir()
    monkeypatch.setattr(state, "images_dir", images_root)
    src_img = images_root / "source.png"
    src_img.write_bytes(_make_png_bytes(128, 128))

    captured = []

    class FakeDistilledPipeline:
        def __init__(self, **kwargs):
            self.verbose = True
            self.generate_audio = False

        def generate_and_save(self, **kwargs):
            captured.append(kwargs)
            Path(kwargs["output_path"]).write_bytes(b"fake-mp4")

    extend_calls = []

    def fake_extend(self, **kwargs):
        extend_calls.append(kwargs)
        Path(kwargs["output_path"]).write_bytes(b"fake-extended")
        return {"output_path": str(kwargs["output_path"]), "peak_memory_gb": 25.0}

    with patch("ltx_pipelines_mlx.distilled.DistilledPipeline", FakeDistilledPipeline), \
         patch.object(LTX2Pipeline, "extend", fake_extend):
        pipe = LTX2Pipeline(model_repo="dgrauet/ltx-2.5-mlx-q4")

        # 1. Guided remix on short clip (3s)
        pipe.generate(
            prompt="Neon rain cyberpunk remix",
            output_path=tmp_path / "guided.mp4",
            width=640,
            height=384,
            num_frames=73,
            fps=24,
            image="/images/source.png",
            image_strength=0.75,
            image_binding="guide",
        )
        # 2. Replace binding preserved across auto-extend (7s = 169f)
        pipe.generate(
            prompt="Slow cinematic zoom",
            output_path=tmp_path / "replace_7s.mp4",
            width=1280,
            height=704,
            num_frames=169,
            fps=24,
            image=str(src_img),
            image_strength=1.0,
            image_binding="replace",
        )

    assert len(captured) == 2
    guide_cond = captured[0]["images"][0]
    assert guide_cond.frame_idx == 0
    assert guide_cond.strength == pytest.approx(0.75)
    assert guide_cond.replaces is False

    rep_cond = captured[1]["images"][0]
    assert rep_cond.frame_idx == 0
    assert rep_cond.strength == pytest.approx(1.0)
    assert rep_cond.replaces is True
    assert captured[1]["num_frames"] == 121
    assert len(extend_calls) == 1
    assert extend_calls[0]["extend_frames"] == 6


def test_director_remix_animate_and_guide_modes(tmp_path, monkeypatch):
    images_root = tmp_path / "images"
    images_root.mkdir()
    monkeypatch.setattr(state, "images_dir", images_root)
    portrait = images_root / "portrait.png"
    portrait.write_bytes(_make_png_bytes(1080, 1920))

    seen_reqs = []

    class FakeVidEngine:
        def generate(self, vid_req, task_id=None):
            seen_reqs.append(vid_req)
            return VideoGenerationResponse(
                created=1798000000,
                model=vid_req.model,
                data=[VideoItem(video_url=f"/videos/{task_id}.mp4")],
                tpm_metrics=VideoMetrics(
                    generation_time_s=10.0,
                    fps_generated=7.3,
                    total_frames=vid_req.num_frames,
                    peak_memory_gb=14.0,
                    resolution=f"{vid_req.width}x{vid_req.height}",
                ),
            )

    async def _fake_load_vid(_model_id):
        return FakeVidEngine()

    async def _fail_if_img_loaded(_model_id):
        raise AssertionError("Stage 1 image engine must NOT load in animate/guide modes")

    director = SceneDirectorPipeline()
    with patch("tpm_mlx.state.get_or_load_video_engine", side_effect=_fake_load_vid), \
         patch("tpm_mlx.state.get_or_load_image_engine", side_effect=_fail_if_img_loaded):
        # Default remix_mode="animate"
        req_anim = SceneDirectorRequest(
            scene_prompt="Gentle wind moving hair, slow dolly in",
            video_model="dgrauet/ltx-2.5-mlx-q4",
            anchor_image_url="/images/portrait.png",
            width=1280,
            height=704,
            num_frames=73,
            fps=24,
        )
        assert req_anim.remix_mode == "animate"
        res_anim = asyncio.run(director.execute_scene(req_anim, task_id="remix_anim"))

        # Explicit remix_mode="guide"
        req_guide = SceneDirectorRequest(
            scene_prompt="Neon rain relighting, camera orbit",
            video_model="dgrauet/ltx-2.5-mlx-q4",
            anchor_image_url="/images/portrait.png",
            remix_mode="guide",
            width=1280,
            height=704,
            num_frames=73,
            fps=24,
        )
        res_guide = asyncio.run(director.execute_scene(req_guide, task_id="remix_guide"))

    # Animate mode assertions
    assert res_anim.status == "completed"
    assert res_anim.anchor_image_url == "/images/portrait.png"
    assert res_anim.tpm_metrics.resolution == "704x1280"
    assert seen_reqs[0].image_binding == "replace"
    assert seen_reqs[0].image_strength == pytest.approx(1.0)
    assert seen_reqs[0].width == 704 and seen_reqs[0].height == 1280
    assert seen_reqs[0].auto_aspect is False

    # Guide mode assertions
    assert res_guide.status == "completed"
    assert res_guide.anchor_image_url == "/images/portrait.png"
    assert seen_reqs[1].image_binding == "guide"
    assert seen_reqs[1].image_strength == pytest.approx(0.75)


def test_director_remix_edit_then_animate_and_unsupported_model(tmp_path, monkeypatch):
    images_root = tmp_path / "images"
    images_root.mkdir()
    monkeypatch.setattr(state, "images_dir", images_root)
    src = images_root / "room.png"
    src.write_bytes(_make_png_bytes(1280, 704))

    events = []

    class FakeEditEngine:
        supports_editing = True

        def edit(self, **kwargs):
            events.append(("edit", kwargs))
            Path(kwargs["output_path"]).write_bytes(_make_png_bytes(1280, 704, color=(20, 220, 255)))
            return SimpleNamespace(path=kwargs["output_path"])

    class FakeVidEngine:
        def generate(self, vid_req, task_id=None):
            events.append(("video", vid_req))
            return VideoGenerationResponse(
                created=1798000000,
                model=vid_req.model,
                data=[VideoItem(video_url=f"/videos/{task_id}.mp4")],
                tpm_metrics=VideoMetrics(
                    generation_time_s=12.0,
                    fps_generated=6.0,
                    total_frames=vid_req.num_frames,
                    peak_memory_gb=15.0,
                    resolution=f"{vid_req.width}x{vid_req.height}",
                ),
            )

    def _fake_unload():
        events.append(("unload_image", None))

    async def _fake_load_img(_model_id):
        return FakeEditEngine()

    async def _fake_load_vid(_model_id):
        return FakeVidEngine()

    director = SceneDirectorPipeline()
    req = SceneDirectorRequest(
        scene_prompt="Transform into cyberpunk rainy Tokyo street",
        edit_prompt="Cyberpunk rainy Tokyo neon background, keep subject",
        video_model="dgrauet/ltx-2.5-mlx-q4",
        anchor_model="OsaurusAI/Qwen-Image-2.1-Turbo-mflux-4bit",
        anchor_image_url="/images/room.png",
        remix_mode="edit_then_animate",
        width=1280,
        height=704,
        num_frames=73,
        fps=24,
    )

    with patch("tpm_mlx.state.get_or_load_image_engine", side_effect=_fake_load_img), \
         patch("tpm_mlx.state.unload_image_engine", side_effect=_fake_unload), \
         patch("tpm_mlx.state.get_or_load_video_engine", side_effect=_fake_load_vid), \
         patch("tpm_mlx.director_video.reclaim_metal_memory"):
        res = asyncio.run(director.execute_scene(req, task_id="remix_edit_01"))

    assert [e[0] for e in events] == ["edit", "unload_image", "video"]
    assert events[0][1]["image_paths"] == [str(src.resolve())]
    assert events[0][1]["prompt"] == "Cyberpunk rainy Tokyo neon background, keep subject"
    assert res.anchor_image_url == "/images/remix_anchor_remix_edit_01.png"
    assert events[2][1].image_url == str((images_root / "remix_anchor_remix_edit_01.png").resolve())
    assert events[2][1].image_binding == "replace"

    # Unsupported anchor_model raises ValueError
    class FakeNonEditEngine:
        supports_editing = False

    async def _fake_load_non_edit(_model_id):
        return FakeNonEditEngine()

    with patch("tpm_mlx.state.get_or_load_image_engine", side_effect=_fake_load_non_edit):
        with pytest.raises(ValueError, match="does not support instruction-based image editing"):
            asyncio.run(director.execute_scene(req, task_id="remix_edit_fail"))


def test_remix_api_json_and_multipart_endpoints(tmp_path, monkeypatch):
    images_root = tmp_path / "images"
    images_root.mkdir()
    monkeypatch.setattr(state, "images_dir", images_root)
    monkeypatch.setattr("tpm_mlx.routes.video.DIRECTOR_TASKS", {})
    src = images_root / "api_src.png"
    src.write_bytes(_make_png_bytes(640, 384))

    client = TestClient(app)

    fake_req = SceneDirectorRequest(
        scene_prompt="test",
        video_model="dgrauet/ltx-2.5-mlx-q4",
    )
    assert fake_req.remix_mode == "animate"

    async def _fake_execute_scene(req, task_id=None, progress_cb=None):
        return SceneDirectorResponse(
            created=1795000000,
            task_id=task_id or "task_scene_mock",
            model=req.video_model,
            status="completed",
            stage="completed",
            director_treatment=DirectorTreatment(
                scene_concept=req.scene_prompt,
                anchor_prompt=req.scene_prompt,
                motion_prompt=req.scene_prompt,
                camera_trajectory="static",
                optical_framing="medium",
                lighting_setup="natural",
                continuity_notes="mock",
            ),
            video_url="/videos/mock_remix.mp4",
            progress=1.0,
        )

    with patch("tpm_mlx.routes.video.DIRECTOR_PIPELINE.execute_scene", new=_fake_execute_scene), \
         patch("tpm_mlx.state._check_memory_admission"):
        # 1. JSON with server-relative /images/...
        r_json = client.post(
            "/v1/video/remix?async=true",
            json={
                "image_url": "/images/api_src.png",
                "prompt": "Slow pan across the landscape",
                "resolution": "720p",
                "num_frames": 73,
            },
        )
        assert r_json.status_code == 202
        body = r_json.json()
        assert body["model"] == "dgrauet/ltx-2.5-mlx-q4"
        assert body["anchor_image_url"] == "/images/api_src.png"
        assert body["task_id"].startswith("task_scene_")

        # 2. JSON with base64 data URI (never echoed raw in response)
        r_b64 = client.post(
            "/v1/video/remix?async=true",
            json={
                "image_url": _make_data_uri(64, 64),
                "prompt": "Add falling snow",
                "remix_mode": "guide",
            },
        )
        assert r_b64.status_code == 202
        assert r_b64.json()["anchor_image_url"].startswith("/images/uploads/remix_")

        # 3. Multipart file upload
        r_mp = client.post(
            "/v1/video/remix?async=true",
            data={"prompt": "Golden hour breeze", "remix_mode": "animate", "num_frames": "73"},
            files={"image": ("photo.png", _make_png_bytes(128, 128), "image/png")},
        )
        assert r_mp.status_code == 202
        assert r_mp.json()["anchor_image_url"].startswith("/images/uploads/remix_")

        # 4. Multipart missing file -> 422
        r_missing = client.post("/v1/video/remix", data={"prompt": "No image"})
        assert r_missing.status_code == 422

        # 5. Multipart corrupt file -> 400
        r_bad = client.post(
            "/v1/video/remix",
            data={"prompt": "Corrupt"},
            files={"image": ("bad.png", b"not-a-real-png", "image/png")},
        )
        assert r_bad.status_code == 400

        # 6. JSON path traversal -> 400
        r_trav = client.post(
            "/v1/video/remix",
            json={"image_url": "/images/../../etc/passwd", "prompt": "Nope"},
        )
        assert r_trav.status_code == 400


def test_get_cached_models_discovers_ltx_model_dir(tmp_path, monkeypatch):
    """Flat TPM_LTX_MODEL_DIR directory should be registered as a cached video model."""
    from tpm_mlx.utils import get_cached_models

    ltx_dir = tmp_path / "ltx-2.5-mlx-q4"
    ltx_dir.mkdir()
    (ltx_dir / "transformer-distilled.safetensors").write_bytes(b"stub-weights")
    (ltx_dir / "config.json").write_text('{"model_type": "ltx_video"}')

    monkeypatch.setenv("TPM_LTX_MODEL_DIR", str(ltx_dir))
    monkeypatch.delenv("TPM_EXTRA_MODELS_DIRS", raising=False)

    models = get_cached_models()
    matches = [m for m in models if m["repo_id"] == "dgrauet/ltx-2.5-mlx-q4"]
    assert len(matches) == 1
    assert matches[0]["is_video"] is True
    assert matches[0]["source"] == "local_env"
    assert matches[0]["size_on_disk"] > 0
