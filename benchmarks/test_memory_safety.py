# Copyright © 2026 TPM-MLX Authors. All rights reserved.

"""Unit tests for GPU transition lock, busy_counts guards, memory admission, RSS/cleanup, and FIFO Director serialization."""

import asyncio
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from fastapi.testclient import TestClient

from tpm_mlx import state
from tpm_mlx.director_video import SceneDirectorPipeline
from tpm_mlx.schemas.video import (
    SceneDirectorRequest,
    VideoGenerationResponse,
    VideoItem,
    VideoMetrics,
)
from tpm_mlx.server import app
from tpm_mlx.utils import configure_metal_memory, estimate_required_memory_gb, reclaim_metal_memory


def test_busy_guard_blocks_midflight_eviction(monkeypatch):
    """load_engine / get_or_load_image_engine MUST refuse to evict an active video job."""
    monkeypatch.setenv("TPM_DISABLE_MEMORY_ADMISSION", "1")
    fake_video = MagicMock()
    monkeypatch.setattr(state, "video_engine", fake_video)
    monkeypatch.setattr(state, "loaded_video_model_id", "PocketAiHub/Wan2.2-T2V-A14B-MLX")
    monkeypatch.setitem(state.busy_counts, "video", 1)

    with pytest.raises(state.EngineBusyError) as exc_img:
        state._ensure_other_engines_evictable_and_unload(keep="image", target_model="flux2-klein-4b")
    assert exc_img.value.modality == "video"
    # Video engine MUST remain untouched
    assert state.video_engine is fake_video

    with pytest.raises(state.EngineBusyError) as exc_txt:
        state._ensure_other_engines_evictable_and_unload(keep="text", target_model="gemma-4-e4b-it-4bit")
    assert exc_txt.value.modality == "video"
    assert state.video_engine is fake_video


def test_memory_admission_check_blocks_and_allows(monkeypatch):
    """Pre-load free-RAM admission check rejects loads without enough headroom."""
    monkeypatch.delenv("TPM_DISABLE_MEMORY_ADMISSION", raising=False)
    monkeypatch.setenv("TPM_MIN_HEADROOM_GB", "8.0")

    assert estimate_required_memory_gb("video", "PocketAiHub/Wan2.2-T2V-A14B-MLX") == 28.0
    assert estimate_required_memory_gb("text", "mlx-community/Qwen3.6-35B-A3B-4bit") == 20.0

    # 20 GB available < 28 + 8 = 36 GB required for Wan2.2 -> reject
    with patch("tpm_mlx.state.get_available_memory_gb", return_value=20.0):
        with pytest.raises(state.MemoryAdmissionError) as exc:
            state._check_memory_admission("video", "PocketAiHub/Wan2.2-T2V-A14B-MLX")
        assert exc.value.available_gb == 20.0
        assert exc.value.required_gb == 28.0

    # 40 GB available >= 28 + 8 = 36 GB -> allow
    with patch("tpm_mlx.state.get_available_memory_gb", return_value=40.0):
        state._check_memory_admission("video", "PocketAiHub/Wan2.2-T2V-A14B-MLX")

    # Explicitly disabled -> allow even when low
    monkeypatch.setenv("TPM_DISABLE_MEMORY_ADMISSION", "1")
    with patch("tpm_mlx.state.get_available_memory_gb", return_value=2.0):
        state._check_memory_admission("video", "PocketAiHub/Wan2.2-T2V-A14B-MLX")


def test_unload_text_engine_clears_draft_model_and_mtp_head(monkeypatch):
    """unload_text_engine explicitly drops real MLXEngine attrs (draft_model, mtp_head, etc.) and double-collects."""
    fake_eng = SimpleNamespace(
        model=object(),
        processor=object(),
        draft_model=object(),
        mtp_head=object(),
        tokenizer=object(),
        config=object(),
        cache=object(),
        kv_cache=object(),
        prompt_cache=object(),
    )
    monkeypatch.setattr(state, "engine", fake_eng)
    monkeypatch.setattr(state, "loaded_model_id", "mlx-community/Qwen3.6-35B-A3B-4bit")
    monkeypatch.setattr(state, "loaded_draft_model_id", "mlx-community/Qwen3.6-MTP")

    collect_calls = []
    with patch("tpm_mlx.utils.gc.collect", side_effect=lambda: collect_calls.append(1) or 0), \
         patch("tpm_mlx.state.update_process_title"):
        state.unload_text_engine()

    assert state.engine is None
    assert state.loaded_model_id is None
    assert state.loaded_draft_model_id is None
    for attr in ("model", "processor", "draft_model", "mtp_head", "tokenizer", "config", "cache", "kv_cache", "prompt_cache"):
        assert not hasattr(fake_eng, attr), f"Expected attribute '{attr}' to be deleted"
    assert len(collect_calls) == 2


def test_configure_metal_memory_sets_active_limit(monkeypatch):
    """configure_metal_memory configures both cache limit and active memory ceiling."""
    monkeypatch.setenv("TPM_MLX_METAL_CACHE_LIMIT_GB", "3.0")
    monkeypatch.setenv("TPM_MLX_MEMORY_LIMIT_GB", "48.0")
    with patch("mlx.core.set_cache_limit") as mock_cache, \
         patch("mlx.core.set_memory_limit") as mock_mem:
        configure_metal_memory()
    mock_cache.assert_called_once_with(int(3.0 * 1024 ** 3))
    mock_mem.assert_called_once_with(int(48.0 * 1024 ** 3))


def test_scene_director_fifo_serialization():
    """Overlapping Scene Director jobs run strictly one at a time (FIFO), never interleaving Stage 1/2."""
    pipeline = SceneDirectorPipeline()
    events = []

    mock_img = MagicMock()
    mock_vid = MagicMock()

    async def _fake_load_img(model_id=None):
        events.append("img_start")
        await asyncio.sleep(0.05)
        events.append("img_end")
        return mock_img

    async def _fake_load_vid(model_id=None):
        events.append("vid_start")
        await asyncio.sleep(0.05)
        events.append("vid_end")
        return mock_vid

    mock_img.generate.side_effect = lambda **kw: Path(kw["output_path"]).write_bytes(b"png")
    mock_vid.generate.return_value = VideoGenerationResponse(
        created=0,
        data=[VideoItem(video_url="/videos/mock_fifo.mp4")],
        tpm_metrics=VideoMetrics(generation_time_s=0.1, fps_generated=10.0, total_frames=5, peak_memory_gb=1.0, resolution="64x64"),
    )

    async def _run():
        with patch("tpm_mlx.state.get_or_load_image_engine", new=_fake_load_img), \
             patch("tpm_mlx.state.get_or_load_video_engine", new=_fake_load_vid), \
             patch("tpm_mlx.state.unload_image_engine"):
            req = SceneDirectorRequest(scene_prompt="test", num_frames=5, width=64, height=64)
            stages_b = []
            t1 = asyncio.create_task(pipeline.execute_scene(req, task_id="fifo_1"))
            await asyncio.sleep(0.01)
            t2 = asyncio.create_task(
                pipeline.execute_scene(req, task_id="fifo_2", progress_cb=lambda pct, s: stages_b.append(s))
            )
            await asyncio.gather(t1, t2)
            assert "queued" in stages_b

    asyncio.run(_run())
    # Must complete job 1 entirely before job 2 starts Stage 1
    assert events == [
        "img_start", "img_end", "vid_start", "vid_end",
        "img_start", "img_end", "vid_start", "vid_end",
    ]


def test_video_routes_map_busy_and_admission_to_503():
    """EngineBusyError and MemoryAdmissionError return HTTP 503 with Retry-After header."""
    client = TestClient(app)

    with patch("tpm_mlx.routes.video.DIRECTOR_PIPELINE.execute_scene", new=AsyncMock(side_effect=state.EngineBusyError("video", 1, "image"))):
        r1 = client.post("/v1/video/director/scene", json={"scene_prompt": "alpine train"})
        assert r1.status_code == 503
        assert r1.headers.get("Retry-After") == "30"

    with patch("tpm_mlx.routes.video.DIRECTOR_PIPELINE.execute_scene", new=AsyncMock(side_effect=state.MemoryAdmissionError("Wan2.2", 28.0, 12.0, 8.0))):
        r2 = client.post("/v1/video/director/scene", json={"scene_prompt": "alpine train"})
        assert r2.status_code == 503
        assert r2.headers.get("Retry-After") == "30"


def test_peer_ports_lock_and_bidirectional_coordination(tmp_path, monkeypatch):
    """Validates TPM_PEER_PORTS parsing, flock contention, peer busy blocking, and idle peer eviction."""
    monkeypatch.delenv("TPM_DISABLE_PEER_COORD", raising=False)
    monkeypatch.delenv("TPM_DISABLE_GPU_LOCK", raising=False)
    monkeypatch.setenv("TPM_PORT", "2506")
    monkeypatch.setenv("TPM_PEER_PORTS", "2505, 2506, 2507, bad")
    assert state.get_peer_ports() == [2505, 2507]

    # Advisory flock contention raises EngineBusyError cleanly
    lock_file = tmp_path / "gpu.lock"
    monkeypatch.setenv("TPM_GPU_LOCK_PATH", str(lock_file))
    with state.cross_daemon_gpu_lock("video"):
        with pytest.raises(state.EngineBusyError) as exc:
            with state.cross_daemon_gpu_lock("text"):
                pass
        assert exc.value.modality == "peer:lock"

    # Peer 2505 busy with video -> refuse loading Qwen3.6-35B on 2506!
    def _mock_peer_busy(url, method="GET", payload=None, timeout=2.0):
        return 200, {
            "status": "healthy",
            "busy_counts": {"video": 1},
            "is_loading": False,
            "active_models": {"video": "PocketAiHub/Wan2.2-T2V-A14B-MLX"},
        }

    with patch("tpm_mlx.state._http_json", side_effect=_mock_peer_busy):
        with pytest.raises(state.EngineBusyError) as exc_busy:
            state.coordinate_peers_before_load(keep="text", target_model="mlx-community/Qwen3.6-35B-A3B-4bit")
        assert exc_busy.value.modality == "peer:2505:video"

    # Peer 2505 idle with loaded model -> sends POST /v1/unload and succeeds on 200
    calls = []

    def _mock_peer_idle(url, method="GET", payload=None, timeout=2.0):
        calls.append((method, url))
        if method == "GET":
            return 200, {
                "status": "healthy",
                "busy_counts": {"video": 0, "text": 0},
                "is_loading": False,
                "active_models": {"video": "PocketAiHub/Wan2.2-T2V-A14B-MLX"},
            }
        return 200, {"status": "unloaded"}

    with patch("tpm_mlx.state._http_json", side_effect=_mock_peer_idle):
        state.coordinate_peers_before_load(keep="text", target_model="mlx-community/Qwen3.6-35B-A3B-4bit")
    assert ("POST", "http://127.0.0.1:2505/v1/unload") in calls
    assert ("POST", "http://127.0.0.1:2507/v1/unload") in calls

    # Peer returning 409 Conflict during unload race -> raises EngineBusyError
    def _mock_peer_race(url, method="GET", payload=None, timeout=2.0):
        if method == "GET":
            return 200, {"busy_counts": {}, "is_loading": False, "active_models": {"text": "m"}}
        return 409, {"detail": "busy"}

    with patch("tpm_mlx.state._http_json", side_effect=_mock_peer_race):
        with pytest.raises(state.EngineBusyError):
            state.coordinate_peers_before_load(keep="video", target_model="Wan2.2")


def test_status_endpoint_exposes_busy_counts_and_rss():
    """GET /v1/status exposes busy_counts, is_loading, rss_gb, and available_memory_gb for peers."""
    client = TestClient(app)
    resp = client.get("/v1/status")
    assert resp.status_code == 200
    data = resp.json()
    assert "busy_counts" in data
    assert "is_loading" in data
    assert "rss_gb" in data
    assert "available_memory_gb" in data


def test_unload_endpoint_handles_video_idle_and_busy(monkeypatch):
    """POST /v1/unload must evict idle video_engine on 'all'/'video' and return 409 when busy."""
    client = TestClient(app)
    fake_video = MagicMock()
    monkeypatch.setattr(state, "video_engine", fake_video)
    monkeypatch.setattr(state, "loaded_video_model_id", "PocketAiHub/Wan2.2-T2V-A14B-MLX")

    # Busy -> 409 Conflict
    monkeypatch.setitem(state.busy_counts, "video", 1)
    r_busy = client.post("/v1/unload", json={"modality": "all"})
    assert r_busy.status_code == 409
    assert state.video_engine is fake_video

    # Idle -> evicts video and lists "video" in unloaded
    monkeypatch.setitem(state.busy_counts, "video", 0)
    r_ok = client.post("/v1/unload", json={"modality": "all"})
    assert r_ok.status_code == 200
    assert "video" in r_ok.json()["unloaded"]
    assert state.video_engine is None


def test_global_503_handler_and_async_precheck(monkeypatch):
    """Global exception handlers return 503 + Retry-After on non-video routes; async=true prechecks before 202."""
    client = TestClient(app)

    # Non-video route (models/load) raising EngineBusyError -> 503 + Retry-After: 30
    with patch("tpm_mlx.routes.chat.state.load_engine", new=AsyncMock(side_effect=state.EngineBusyError("video", 1, "text"))):
        monkeypatch.setattr(state, "engine", None)
        monkeypatch.setattr(state, "is_loading", False)
        r_chat = client.post("/v1/chat/completions", json={"model": "gemma-4-e4b-it-4bit", "messages": [{"role": "user", "content": "hi"}]})
        assert r_chat.status_code == 503
        assert r_chat.headers.get("Retry-After") == "30"

    # Async director scene returns 503 (NOT 202) if a non-video modality is busy
    monkeypatch.setitem(state.busy_counts, "text", 1)
    r_scene = client.post("/v1/video/director/scene?async=true", json={"scene_prompt": "alpine train"})
    assert r_scene.status_code == 503
    assert r_scene.headers.get("Retry-After") == "30"
    monkeypatch.setitem(state.busy_counts, "text", 0)

    # Async director scene returns 503 (NOT 202) if RAM admission fails
    monkeypatch.delenv("TPM_DISABLE_MEMORY_ADMISSION", raising=False)
    monkeypatch.setenv("TPM_MIN_HEADROOM_GB", "8.0")
    with patch("tpm_mlx.state.get_available_memory_gb", return_value=2.0):
        r_ram = client.post("/v1/video/director/scene?async=true", json={"scene_prompt": "alpine train"})
        assert r_ram.status_code == 503
        assert r_ram.headers.get("Retry-After") == "30"


def test_director_cancel_endpoint_and_anchor_default(monkeypatch):
    """Cancel endpoint marks tasks cancelled cooperatively and anchor_model defaults to local Qwen-Image-2.1-Turbo."""
    from tpm_mlx.routes import video as video_routes

    monkeypatch.delenv("TPM_DEFAULT_ANCHOR_MODEL", raising=False)
    req = SceneDirectorRequest(scene_prompt="test")
    assert req.anchor_model == "OsaurusAI/Qwen-Image-2.1-Turbo-mflux-4bit"

    monkeypatch.setenv("TPM_DEFAULT_ANCHOR_MODEL", "custom/anchor-model")
    assert SceneDirectorRequest(scene_prompt="test").anchor_model == "custom/anchor-model"

    # Pre-cancelled queued scene aborts immediately before Stage 1
    pipeline = SceneDirectorPipeline()
    pipeline.request_cancel("cancel_me_01")
    with patch("tpm_mlx.state.get_or_load_image_engine") as mock_img:
        res = asyncio.run(pipeline.execute_scene(req, task_id="cancel_me_01"))
        assert res.status == "cancelled"
        assert res.stage == "cancelled"
        assert not mock_img.called

    # HTTP cancel route
    client = TestClient(app)
    video_routes.DIRECTOR_TASKS["task_scene_canc"] = res.model_copy(update={"task_id": "task_scene_canc", "status": "processing", "stage": "queued"})
    r = client.post("/v1/video/director/tasks/task_scene_canc/cancel")
    assert r.status_code == 200
    assert r.json()["status"] == "cancelled"
    assert video_routes.DIRECTOR_TASKS["task_scene_canc"].status == "cancelled"
    video_routes.DIRECTOR_PIPELINE._clear_cancel("task_scene_canc")
    del video_routes.DIRECTOR_TASKS["task_scene_canc"]
