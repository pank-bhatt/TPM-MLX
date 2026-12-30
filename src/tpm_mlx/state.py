# Copyright © 2026 TPM-MLX Authors. All rights reserved.

"""
Centralized application state and model lifecycle management for TPM-MLX.
Manages global MLX thread affinity, model loading locks, KV caches,
and unified memory cache eviction for both LLM and Diffusion image engines.
"""

import os
import gc
import time
import asyncio
import logging
from contextlib import contextmanager
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from typing import Optional, Any, Dict, List

import mlx.core as mx

from tpm_mlx.engine import MLXEngine
from tpm_mlx.utils import (
    estimate_required_memory_gb,
    get_active_memory_gb,
    get_available_memory_gb,
    get_cached_models,
    get_logger,
    get_process_rss_gb,
    reclaim_metal_memory,
    update_process_title,
)


class EngineBusyError(RuntimeError):
    """Raised when a model transition would evict another modality currently running inference."""

    def __init__(self, modality: str, busy_count: int, requested_modality: str = ""):
        self.modality = modality
        self.busy_count = busy_count
        self.requested_modality = requested_modality
        super().__init__(
            f"GPU busy: cannot load '{requested_modality or 'model'}' while '{modality}' "
            f"has {busy_count} active inference job(s). Retry once finished."
        )


class MemoryAdmissionError(RuntimeError):
    """Raised when available system RAM is insufficient to safely load a heavy model."""

    def __init__(self, model_id: str, required_gb: float, available_gb: float, headroom_gb: float):
        self.model_id = model_id
        self.required_gb = required_gb
        self.available_gb = available_gb
        self.headroom_gb = headroom_gb
        super().__init__(
            f"Insufficient free RAM to load '{model_id}': "
            f"available={available_gb:.1f} GB < required={required_gb:.1f} GB + headroom={headroom_gb:.1f} GB."
        )


# Single global lock serializing cross-modality model load/eviction transitions
engine_transition_lock = asyncio.Lock()

logger = get_logger("state")

def _init_mlx_thread():
    """Initializes MLX GPU stream affinity for the dedicated worker thread."""
    try:
        import mlx.core as mx
        mx.set_default_device(mx.gpu)
    except Exception:
        pass


# MLX requires GPU stream affinity; all MLX ops run on a dedicated single-thread worker.
mlx_executor = ThreadPoolExecutor(
    max_workers=1,
    thread_name_prefix="mlx_thread",
    initializer=_init_mlx_thread,
)

# Global text/vision LLM engine state
engine: Optional[MLXEngine] = None
loaded_model_id: Optional[str] = None
loaded_draft_model_id: Optional[str] = None
model_loading_lock = asyncio.Lock()

# Model loading lifecycle telemetry and in-flight tracking
is_loading: bool = False
loading_model_id: Optional[str] = None
loading_start_time: Optional[float] = None
loading_task: Optional[asyncio.Task] = None
loading_error: Optional[str] = None

# Global image diffusion engine state (lazy-loaded on demand)
image_engine: Optional[Any] = None
loaded_image_model_id: Optional[str] = None
image_loading_lock = asyncio.Lock()

# Global embedding engine state (EmbeddingGemma 2 4-bit)
embedding_engine: Optional[Any] = None
loaded_embedding_model_id: Optional[str] = None
embedding_loading_lock = asyncio.Lock()
DEFAULT_EMBEDDING_MODEL = os.environ.get("TPM_DEFAULT_EMBEDDING_MODEL", "mlx-community/embeddinggemma-2-4bit")

# Global 3D generation engine state (Hunyuan3D 2.1)
three_d_engine: Optional[Any] = None
loaded_3d_model_id: Optional[str] = None
three_d_loading_lock = asyncio.Lock()
DEFAULT_3D_MODEL = os.environ.get("TPM_DEFAULT_3D_MODEL", "dgrauet/hunyuan3d-2.1-mlx")

# Global Video generation engine state (Apple FastFrames-S)
video_engine: Optional[Any] = None
loaded_video_model_id: Optional[str] = None
video_loading_lock = asyncio.Lock()
DEFAULT_VIDEO_MODEL = os.environ.get("TPM_DEFAULT_VIDEO_MODEL", "PocketAiHub/Wan2.2-T2V-A14B-MLX")

# Global Audio STT engine state (Whisper via mlx-audio; coexists with LLM & Embedding)
stt_engine: Optional[Any] = None
loaded_stt_model_id: Optional[str] = None
stt_loading_lock = asyncio.Lock()
DEFAULT_STT_MODEL = os.environ.get("TPM_DEFAULT_STT_MODEL", "mlx-community/whisper-large-v3-turbo")

# Global Audio TTS engine state (Chatterbox / Kokoro via mlx-audio; coexists with LLM & Embedding)
tts_engine: Optional[Any] = None
loaded_tts_model_id: Optional[str] = None
tts_loading_lock = asyncio.Lock()
DEFAULT_TTS_MODEL = os.environ.get("TPM_DEFAULT_TTS_MODEL", "mlx-community/chatterbox-multilingual-v3")

# Directory paths for static frontend assets, generated images, 3D models, videos, and audio
static_dir = Path(__file__).parent / "static"
images_dir = static_dir / "images"
images_dir.mkdir(parents=True, exist_ok=True)
models_3d_dir = static_dir / "models_3d"
models_3d_dir.mkdir(parents=True, exist_ok=True)
videos_dir = static_dir / "videos"
videos_dir.mkdir(parents=True, exist_ok=True)
audio_dir = static_dir / "audio"
audio_dir.mkdir(parents=True, exist_ok=True)

# Default pre-allocated KV cache capacity
default_max_kv_size = 4096

# Idle eviction and active request tracking
# Default idle timeouts in seconds (0 to disable eviction):
# 3D: 300s (5 min) - large ~7 GB shape pipeline
# Video: 300s (5 min) - FastFrames-S video pipeline
# Image: 300s (5 min) - large ~8.5 GB diffusion pipeline
# Text: 900s (15 min) - primary conversational LLM
# Embedding: 600s (10 min) - embedding engine
DEFAULT_IDLE_TIMEOUT = int(os.environ.get("TPM_IDLE_TIMEOUT", "300"))
IDLE_TIMEOUT_3D = int(os.environ.get("TPM_IDLE_TIMEOUT_3D", str(DEFAULT_IDLE_TIMEOUT)))
IDLE_TIMEOUT_VIDEO = int(os.environ.get("TPM_IDLE_TIMEOUT_VIDEO", str(DEFAULT_IDLE_TIMEOUT)))
IDLE_TIMEOUT_IMAGE = int(os.environ.get("TPM_IDLE_TIMEOUT_IMAGE", str(DEFAULT_IDLE_TIMEOUT)))
IDLE_TIMEOUT_TEXT = int(os.environ.get("TPM_IDLE_TIMEOUT_TEXT", str(os.environ.get("TPM_IDLE_TIMEOUT", "900"))))
IDLE_TIMEOUT_EMBEDDING = int(os.environ.get("TPM_IDLE_TIMEOUT_EMBEDDING", "600"))
IDLE_TIMEOUT_AUDIO = int(os.environ.get("TPM_IDLE_TIMEOUT_AUDIO", str(DEFAULT_IDLE_TIMEOUT)))

busy_counts: Dict[str, int] = {
    "text": 0,
    "image": 0,
    "3d": 0,
    "embedding": 0,
    "video": 0,
    "audio_stt": 0,
    "audio_tts": 0,
}

last_completed: Dict[str, float] = {
    "text": time.time(),
    "image": time.time(),
    "3d": time.time(),
    "embedding": time.time(),
    "video": time.time(),
    "audio_stt": time.time(),
    "audio_tts": time.time(),
}


@contextmanager
def active_inference(modality: str):
    """Context manager to guarantee an engine is never evicted while actively executing inference.

    Increments in-flight busy count on entry; decrements and marks last_completed on exit.
    """
    busy_counts[modality] = busy_counts.get(modality, 0) + 1
    try:
        yield
    finally:
        busy_counts[modality] = max(0, busy_counts.get(modality, 1) - 1)
        last_completed[modality] = time.time()


def unload_all_engines() -> dict:
    """Evicts all active idle engines (Text, Image, 3D, Embedding) and flushes Metal Unified Memory."""
    unloaded = []
    if engine is not None and busy_counts.get("text", 0) == 0:
        unload_text_engine()
        unloaded.append("text")
    if image_engine is not None and busy_counts.get("image", 0) == 0:
        unload_image_engine()
        unloaded.append("image")
    if three_d_engine is not None and busy_counts.get("3d", 0) == 0:
        unload_3d_engine()
        unloaded.append("3d")
    if video_engine is not None and busy_counts.get("video", 0) == 0:
        unload_video_engine()
        unloaded.append("video")
    if embedding_engine is not None and busy_counts.get("embedding", 0) == 0:
        unload_embedding_engine()
        unloaded.append("embedding")
    if stt_engine is not None and busy_counts.get("audio_stt", 0) == 0:
        unload_stt_engine()
        unloaded.append("audio_stt")
    if tts_engine is not None and busy_counts.get("audio_tts", 0) == 0:
        unload_tts_engine()
        unloaded.append("audio_tts")
    reclaim_metal_memory()
    return {
        "unloaded": unloaded,
        "active_memory_gb": round(get_active_memory_gb(), 2),
    }


def is_stt_repo(repo_id: Optional[str]) -> bool:
    """Checks whether a Hugging Face repository ID corresponds to a dedicated STT model (Whisper)."""
    if not repo_id:
        return False
    return "whisper" in repo_id.lower()


def is_tts_repo(repo_id: Optional[str]) -> bool:
    """Checks whether a Hugging Face repository ID corresponds to a dedicated TTS model."""
    if not repo_id:
        return False
    lower = repo_id.lower()
    return any(k in lower for k in ("chatterbox", "kokoro", "dia", "csm", "orpheus", "spark-tts", "marvis", "sesame"))


def is_audio_repo(repo_id: Optional[str]) -> bool:
    """Checks whether a Hugging Face repository ID corresponds to a dedicated STT or TTS model."""
    return is_stt_repo(repo_id) or is_tts_repo(repo_id)


def is_video_repo(repo_id: Optional[str]) -> bool:
    """Checks whether a Hugging Face repository ID corresponds to a Video model."""
    if not repo_id:
        return False
    lower = repo_id.lower()
    return any(k in lower for k in ("video", "fastframes", "wan", "phantom", "cogvideo", "ltx"))


def is_3d_repo(repo_id: Optional[str]) -> bool:
    """Checks whether a Hugging Face repository ID corresponds to a 3D geometry model."""
    if not repo_id:
        return False
    lower = repo_id.lower()
    return any(k in lower for k in ("3d", "hunyuan3d", "hy3d", "flito", "shap-e", "triposr", "point-e"))


def is_image_repo(repo_id: Optional[str]) -> bool:
    """Checks whether a Hugging Face repository ID corresponds to an image diffusion model."""
    if not repo_id or is_3d_repo(repo_id):
        return False
    lower = repo_id.lower()
    return (
        any(k in lower for k in ("flux", "diffusion", "klein", "sdxl", "stable-diffusion", "z_image", "z-image", "zimage", "qwen-image", "qwen_image", "studio-image"))
        or ("bonsai" in lower and "image" in lower)
        or ("qwen" in lower and "image" in lower)
    )


def _check_memory_admission(
    modality: str,
    model_id: Optional[str],
    credit_idle_active: bool = False,
) -> None:
    """Fails fast with MemoryAdmissionError if loading would risk a Jetsam kill storm.

    When `credit_idle_active=True` (used by async pre-checks before Mutual Unload runs),
    active Metal memory currently held by idle evictable engines on this daemon is
    credited toward available RAM.
    """
    if os.environ.get("TPM_DISABLE_MEMORY_ADMISSION", "").strip() in ("1", "true", "yes"):
        return
    headroom_gb = float(os.environ.get("TPM_MIN_HEADROOM_GB", "8.0"))
    if headroom_gb <= 0:
        return
    avail_gb = get_available_memory_gb()
    if avail_gb is None:
        return
    active_gb = get_active_memory_gb()
    effective_avail_gb = avail_gb + active_gb if credit_idle_active else avail_gb
    required_gb = estimate_required_memory_gb(modality, model_id)
    if effective_avail_gb < required_gb + headroom_gb:
        logger.warning(
            f"Memory admission rejected '{model_id}' ({modality}): "
            f"available={effective_avail_gb:.1f} GB (raw={avail_gb:.1f} GB) < "
            f"required={required_gb:.1f} GB + headroom={headroom_gb:.1f} GB "
            f"(Active={active_gb:.2f} GB, RSS={get_process_rss_gb():.2f} GB)."
        )
        raise MemoryAdmissionError(model_id or modality, required_gb, effective_avail_gb, headroom_gb)


def _ensure_other_engines_evictable_and_unload(keep: str, target_model: Optional[str] = None) -> None:
    """Checks busy_counts before evicting conflicting modalities, then enforces free-RAM admission."""
    conflicts: List[tuple] = []
    if keep != "text" and engine is not None:
        conflicts.append(("text", unload_text_engine))
    if keep != "image" and image_engine is not None:
        conflicts.append(("image", unload_image_engine))
    if keep != "3d" and three_d_engine is not None:
        conflicts.append(("3d", unload_3d_engine))
    if keep != "video" and video_engine is not None:
        conflicts.append(("video", unload_video_engine))
    if keep in ("3d", "video") and embedding_engine is not None:
        conflicts.append(("embedding", unload_embedding_engine))
    if keep in ("image", "3d", "video"):
        if stt_engine is not None:
            conflicts.append(("audio_stt", unload_stt_engine))
        if tts_engine is not None:
            conflicts.append(("audio_tts", unload_tts_engine))

    for mod, _ in conflicts:
        cnt = busy_counts.get(mod, 0)
        if cnt > 0:
            raise EngineBusyError(modality=mod, busy_count=cnt, requested_modality=keep)

    for _, unload_fn in conflicts:
        unload_fn()

    _check_memory_admission(keep, target_model)


def unload_text_engine() -> None:
    """
    Unloads active LLM/VLM text engine and flushes Unified Memory and Metal GPU caches.
    """
    global engine, loaded_model_id, loaded_draft_model_id
    if engine is not None:
        logger.info(f"Mutual Unload: Evicting text engine '{loaded_model_id}' from Unified Memory...")
        old_engine = engine
        engine = None
        loaded_model_id = None
        loaded_draft_model_id = None
        for attr in (
            "model",
            "processor",
            "draft_model",
            "drafter",
            "mtp_head",
            "tokenizer",
            "config",
            "cache",
            "kv_cache",
            "prompt_cache",
            "masked_embedding",
        ):
            if hasattr(old_engine, attr):
                try:
                    setattr(old_engine, attr, None)
                    delattr(old_engine, attr)
                except Exception:
                    pass
        del old_engine
        reclaim_metal_memory()
        update_process_title()
        logger.info(
            f"Text engine evicted. Active Unified Memory: {get_active_memory_gb():.2f} GB, "
            f"RSS: {get_process_rss_gb():.2f} GB"
        )


def unload_image_engine() -> None:
    """
    Unloads active image diffusion engine and flushes Unified Memory and Metal GPU caches.
    """
    global image_engine, loaded_image_model_id
    if image_engine is not None:
        logger.info(f"Mutual Unload: Evicting image engine '{loaded_image_model_id}' from Unified Memory...")
        old_img = image_engine
        image_engine = None
        loaded_image_model_id = None
        try:
            old_img.unload()
        except Exception:
            pass
        del old_img
        reclaim_metal_memory()
        update_process_title()
        logger.info(
            f"Image engine evicted. Active Unified Memory: {get_active_memory_gb():.2f} GB, "
            f"RSS: {get_process_rss_gb():.2f} GB"
        )


def unload_3d_engine() -> None:
    """
    Unloads active 3D generation engine and flushes Unified Memory and Metal GPU caches.
    """
    global three_d_engine, loaded_3d_model_id
    if three_d_engine is not None:
        logger.info(f"Mutual Unload: Evicting 3D engine '{loaded_3d_model_id}' from Unified Memory...")
        old_3d = three_d_engine
        three_d_engine = None
        loaded_3d_model_id = None
        try:
            old_3d.unload()
        except Exception:
            pass
        del old_3d
        reclaim_metal_memory()
        update_process_title()
        logger.info(
            f"3D engine evicted. Active Unified Memory: {get_active_memory_gb():.2f} GB, "
            f"RSS: {get_process_rss_gb():.2f} GB"
        )


def unload_video_engine() -> None:
    """
    Unloads active Video generation engine and flushes Unified Memory and Metal GPU caches.
    """
    global video_engine, loaded_video_model_id
    if video_engine is not None:
        logger.info(f"Mutual Unload: Evicting Video engine '{loaded_video_model_id}' from Unified Memory...")
        old_vid = video_engine
        video_engine = None
        loaded_video_model_id = None
        try:
            old_vid.unload()
        except Exception:
            pass
        del old_vid
        reclaim_metal_memory()
        update_process_title()
        logger.info(
            f"Video engine evicted. Active Unified Memory: {get_active_memory_gb():.2f} GB, "
            f"RSS: {get_process_rss_gb():.2f} GB"
        )


def unload_stt_engine() -> None:
    """Unloads active Audio STT engine and flushes Unified Memory and Metal GPU caches."""
    global stt_engine, loaded_stt_model_id
    if stt_engine is not None:
        logger.info(f"Evicting Audio STT engine '{loaded_stt_model_id}' from Unified Memory...")
        old_stt = stt_engine
        stt_engine = None
        loaded_stt_model_id = None
        try:
            old_stt.unload()
        except Exception:
            pass
        del old_stt
        reclaim_metal_memory()
        update_process_title()
        logger.info(f"Audio STT engine evicted. Active Unified Memory: {get_active_memory_gb():.2f} GB")


def unload_tts_engine() -> None:
    """Unloads active Audio TTS engine and flushes Unified Memory and Metal GPU caches."""
    global tts_engine, loaded_tts_model_id
    if tts_engine is not None:
        logger.info(f"Evicting Audio TTS engine '{loaded_tts_model_id}' from Unified Memory...")
        old_tts = tts_engine
        tts_engine = None
        loaded_tts_model_id = None
        try:
            old_tts.unload()
        except Exception:
            pass
        del old_tts
        reclaim_metal_memory()
        update_process_title()
        logger.info(f"Audio TTS engine evicted. Active Unified Memory: {get_active_memory_gb():.2f} GB")



def get_peer_ports() -> List[int]:
    """Parses configured peer daemon ports from TPM_PEER_PORTS, excluding self port."""
    raw = os.environ.get("TPM_PEER_PORTS", "").strip()
    if not raw:
        return []
    try:
        self_port = int(os.environ.get("TPM_PORT", "2505"))
    except ValueError:
        self_port = 2505
    ports: List[int] = []
    for tok in raw.split(","):
        tok = tok.strip()
        if not tok:
            continue
        try:
            p = int(tok)
        except ValueError:
            continue
        if p != self_port and p not in ports:
            ports.append(p)
    return ports


@contextmanager
def cross_daemon_gpu_lock(requested_modality: str = ""):
    """Advisory inter-process lock serializing heavy model transitions across daemons."""
    if os.environ.get("TPM_DISABLE_GPU_LOCK", "").strip() in ("1", "true", "yes"):
        yield
        return
    import fcntl
    lock_path = os.environ.get("TPM_GPU_LOCK_PATH", "/tmp/tpm_mlx_heavy_gpu.lock")
    fh = open(lock_path, "a+")
    try:
        try:
            fcntl.flock(fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise EngineBusyError(
                modality="peer:lock",
                busy_count=1,
                requested_modality=requested_modality,
            )
        yield
    finally:
        try:
            fcntl.flock(fh.fileno(), fcntl.LOCK_UN)
        except Exception:
            pass
        fh.close()


def _http_json(url: str, method: str = "GET", payload: Optional[bytes] = None, timeout: float = 2.0) -> tuple[int, dict]:
    import json as _json
    import urllib.error
    import urllib.request

    headers = {"User-Agent": "TPM-MLX-Peer-Coord/0.7.0"}
    if payload is not None:
        headers["Content-Type"] = "application/json"
    req = urllib.request.Request(url, data=payload, headers=headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            body = resp.read().decode("utf-8", errors="ignore")
            return resp.status, (_json.loads(body) if body else {})
    except urllib.error.HTTPError as he:
        body = he.read().decode("utf-8", errors="ignore") if he.fp else ""
        try:
            data = _json.loads(body) if body else {}
        except Exception:
            data = {}
        return he.code, data


def coordinate_peers_before_load(keep: str, target_model: Optional[str] = None) -> None:
    """Bidirectionally checks peer TPM-MLX daemons before loading a heavy model.

    - If any peer reports active inference on a conflicting/heavy modality (or is mid-load),
      raises EngineBusyError (mapped to HTTP 503 Retry-After: 30) instead of thrashing RAM.
    - If a peer is idle with loaded models, sends POST /v1/unload and verifies HTTP 200.
    """
    if os.environ.get("TPM_DISABLE_PEER_COORD", "").strip() in ("1", "true", "yes"):
        return
    peers = get_peer_ports()
    if not peers:
        return

    for port in peers:
        try:
            code, status_data = _http_json(f"http://127.0.0.1:{port}/v1/status", method="GET", timeout=1.5)
        except Exception as e:
            logger.debug(f"Peer coordination: port {port} offline or unreachable ({e})")
            continue

        if code != 200:
            continue

        peer_busy = status_data.get("busy_counts") or {}
        if status_data.get("is_loading"):
            raise EngineBusyError(modality=f"peer:{port}:loading", busy_count=1, requested_modality=keep)

        for mod, cnt in peer_busy.items():
            if int(cnt or 0) > 0:
                if keep in ("video", "image", "3d") or mod in ("video", "image", "3d", "text"):
                    raise EngineBusyError(
                        modality=f"peer:{port}:{mod}",
                        busy_count=int(cnt),
                        requested_modality=keep,
                    )

        active_models = status_data.get("active_models") or {}
        has_loaded = any(v for v in active_models.values())
        if not has_loaded:
            continue

        try:
            ucode, _ = _http_json(
                f"http://127.0.0.1:{port}/v1/unload",
                method="POST",
                payload=b'{"modality": "all"}',
                timeout=5.0,
            )
            if ucode == 409:
                raise EngineBusyError(modality=f"peer:{port}:busy", busy_count=1, requested_modality=keep)
            if ucode != 200:
                logger.warning(f"Peer port {port} unload returned HTTP {ucode} before loading '{target_model}'")
            else:
                logger.info(f"Peer port {port} evicted cleanly (HTTP 200) before loading '{keep}' ({target_model}).")
        except EngineBusyError:
            raise
        except Exception as e:
            logger.warning(f"Peer coordination: failed unloading idle port {port}: {e}")


def evict_peer_instance(port: int = 2506) -> None:
    """Backwards-compatible single-peer eviction helper."""
    try:
        code, _ = _http_json(
            f"http://127.0.0.1:{port}/v1/unload",
            method="POST",
            payload=b'{"modality": "all"}',
            timeout=1.5,
        )
        logger.info(f"Cross-daemon eviction sent to port {port}: status={code}")
    except Exception as e:
        logger.debug(f"Cross-daemon eviction notice (port {port} offline or idle: {e})")


async def get_or_load_image_engine(model_id: Optional[str] = None) -> Any:
    """
    Dynamically retrieves or initializes the MLX Image Engine.
    Cleans up old weights, performs mutual unload of text and 3D engines, and flushes Metal cache.
    """
    global image_engine, loaded_image_model_id, mlx_executor
    from tpm_mlx.image_engine import MLXImageEngine

    target_model = model_id or loaded_image_model_id or MLXImageEngine.DEFAULT_MODEL

    if image_engine is not None and loaded_image_model_id == target_model:
        return image_engine

    async with engine_transition_lock, image_loading_lock:
        if image_engine is not None and loaded_image_model_id == target_model:
            return image_engine

        # Mutual Unload + Cross-Daemon Coordination + Free-RAM Admission (under advisory lock)
        with cross_daemon_gpu_lock("image"):
            coordinate_peers_before_load(keep="image", target_model=target_model)
            _ensure_other_engines_evictable_and_unload(keep="image", target_model=target_model)

        logger.info(f"Loading image engine with model: {target_model}...")

        # Clean up existing image engine if changing models to free unified memory
        old_img = image_engine
        image_engine = None
        if old_img is not None and loaded_image_model_id != target_model:
            try:
                old_img.unload()
            except Exception:
                pass
            del old_img
            reclaim_metal_memory()

        def init_img():
            try:
                return MLXImageEngine(model_path_or_id=target_model, lazy=False)
            except BrokenPipeError:
                logger.warning("Caught BrokenPipeError during image engine load; retrying once...")
                time.sleep(0.5)
                return MLXImageEngine(model_path_or_id=target_model, lazy=False)

        loop = asyncio.get_running_loop()
        new_img_engine = await loop.run_in_executor(mlx_executor, init_img)
        image_engine = new_img_engine
        loaded_image_model_id = target_model
        last_completed["image"] = time.time()
        update_process_title()
        return image_engine




async def load_engine(
    model_id: str,
    max_kv_size: int,
    draft_model: Optional[str] = None,
    enable_mtp: bool = True,
    num_draft_tokens: Optional[int] = None,
) -> MLXEngine:
    """
    Dynamically loads an LLM/VLM model into unified memory with static KV pre-allocation
    and speculative decoding (MTP head or companion draft assistant).
    """
    global engine, loaded_model_id, loaded_draft_model_id, mlx_executor
    global is_loading, loading_model_id, loading_start_time, loading_task, loading_error

    clean_draft = draft_model if draft_model and draft_model.strip() else None

    # 1. Immediate return if model is already loaded and active in memory
    if (
        engine is not None
        and loaded_model_id == model_id
        and loaded_draft_model_id == clean_draft
        and getattr(engine, "max_kv_size", default_max_kv_size) == max_kv_size
    ):
        logger.info(f"Model {model_id} already loaded and ready in Unified Memory.")
        return engine

    # 2. De-duplicate if load for this exact model is currently active in background
    if is_loading and loading_model_id == model_id and loading_task is not None and not loading_task.done():
        logger.info(f"Model {model_id} is already loading in background; attaching to active task...")
        return await asyncio.shield(loading_task)

    async with engine_transition_lock, model_loading_lock:
        # Re-check inside lock
        if (
            engine is not None
            and loaded_model_id == model_id
            and loaded_draft_model_id == clean_draft
            and getattr(engine, "max_kv_size", default_max_kv_size) == max_kv_size
        ):
            return engine

        # Mutual Unload + Cross-Daemon Coordination + Free-RAM Admission (under advisory lock)
        with cross_daemon_gpu_lock("text"):
            coordinate_peers_before_load(keep="text", target_model=model_id)
            _ensure_other_engines_evictable_and_unload(keep="text", target_model=model_id)

        is_loading = True
        loading_model_id = model_id
        loading_start_time = time.time()
        loading_error = None

        logger.info(f"Loading model: {model_id} (KV Cache Size: {max_kv_size}, Draft: {clean_draft}, MTP: {enable_mtp})...")
        start_time = time.perf_counter()

        # Clean up existing engine and release Metal GPU buffers before loading new model
        old_engine = engine
        engine = None
        loaded_model_id = None
        loaded_draft_model_id = None

        if old_engine is not None:
            for attr in (
                "model",
                "processor",
                "draft_model",
                "drafter",
                "mtp_head",
                "tokenizer",
                "config",
                "cache",
                "kv_cache",
                "prompt_cache",
                "masked_embedding",
            ):
                if hasattr(old_engine, attr):
                    try:
                        setattr(old_engine, attr, None)
                        delattr(old_engine, attr)
                    except Exception:
                        pass
            del old_engine

        def init_engine():
            reclaim_metal_memory()

            try:
                eng = MLXEngine(
                    model_path_or_id=model_id,
                    max_kv_size=max_kv_size,
                    draft_model_path_or_id=clean_draft,
                    enable_mtp=enable_mtp,
                    num_draft_tokens=num_draft_tokens,
                )
            except BrokenPipeError:
                logger.warning("Caught BrokenPipeError during MLX engine load; retrying once...")
                time.sleep(0.5)
                eng = MLXEngine(
                    model_path_or_id=model_id,
                    max_kv_size=max_kv_size,
                    draft_model_path_or_id=clean_draft,
                    enable_mtp=enable_mtp,
                    num_draft_tokens=num_draft_tokens,
                )

            reclaim_metal_memory()

            return eng

        try:
            loop = asyncio.get_running_loop()
            new_engine = await loop.run_in_executor(mlx_executor, init_engine)

            engine = new_engine
            loaded_model_id = model_id
            loaded_draft_model_id = clean_draft
            duration = time.perf_counter() - start_time
            update_process_title()
            logger.info(f"Successfully loaded {model_id} [Speculation: {engine.speculation_mode.upper()}] in {duration:.2f}s")
            return engine

        except Exception as e:
            loading_error = str(e)
            logger.error(f"Failed to load model {model_id}: {e}", exc_info=True)
            engine = None
            loaded_model_id = None
            loaded_draft_model_id = None
            raise
        finally:
            is_loading = False
            loading_model_id = None
            loading_task = None


def unload_embedding_engine() -> None:
    """
    Unloads active embedding engine and flushes Unified Memory and Metal GPU caches.
    """
    global embedding_engine, loaded_embedding_model_id
    if embedding_engine is not None:
        logger.info(f"Evicting embedding engine '{loaded_embedding_model_id}' from Unified Memory...")
        old_engine = embedding_engine
        embedding_engine = None
        loaded_embedding_model_id = None
        try:
            del old_engine.model
            del old_engine.processor
        except Exception:
            pass
        del old_engine
        reclaim_metal_memory()
        logger.info(f"Embedding engine evicted. Active Unified Memory: {get_active_memory_gb():.2f} GB")


class MLXEmbeddingEngine:
    """
    High-performance sovereign embedding engine powered by EmbeddingGemma 2 (4-bit Gemma 4 architecture).
    Provides MRL (Matryoshka Representation Learning) dimension slicing and unified memory acceleration.
    """
    def __init__(self, model_id: str = DEFAULT_EMBEDDING_MODEL):
        from mlx_vlm.embedding_loader import load_embedding_model
        from mlx_vlm.utils import load_processor, get_model_path
        logger.info(f"Loading embedding model: {model_id}...")
        self.model_id = model_id
        model_path = get_model_path(model_id)
        self.model = load_embedding_model(model_path)
        self.processor = load_processor(model_path)
        logger.info(f"Embedding model {model_id} loaded successfully.")

    def embed(self, texts: list[str], dimensions: Optional[int] = None) -> tuple[list[list[float]], int]:
        """
        Embeds a list of texts and returns (embeddings, total_tokens).
        Supports Matryoshka Representation Learning (MRL) dimension slicing and L2-normalization.
        """
        if not texts:
            return [], 0

        embed_dict = self.processor(text=texts, return_tensors="mlx", padding=True)
        res = self.model(**embed_dict)
        text_embeds = res.text_embeds

        # Apply Matryoshka Representation Learning (MRL) dimension truncation
        if dimensions is not None and dimensions < text_embeds.shape[-1]:
            text_embeds = text_embeds[:, :dimensions]
            # Re-normalize truncated embeddings to unit norm
            norms = mx.linalg.norm(text_embeds, axis=-1, keepdims=True)
            text_embeds = text_embeds / mx.maximum(norms, 1e-12)

        mx.eval(text_embeds)
        total_tokens = int(embed_dict["input_ids"].size)
        return text_embeds.tolist(), total_tokens


async def get_or_load_embedding_engine(model_id: Optional[str] = None) -> MLXEmbeddingEngine:
    """
    Retrieves or lazy-loads the requested sovereign embedding engine.
    """
    global embedding_engine, loaded_embedding_model_id
    target_id = model_id or DEFAULT_EMBEDDING_MODEL
    # Normalize aliases
    if target_id in ("google/embeddinggemma-2", "embeddinggemma-2", "text-embedding-3-small", "default"):
        target_id = DEFAULT_EMBEDDING_MODEL

    if embedding_engine is not None and loaded_embedding_model_id == target_id:
        return embedding_engine

    async with embedding_loading_lock:
        if embedding_engine is not None and loaded_embedding_model_id == target_id:
            return embedding_engine

        loop = asyncio.get_running_loop()

        def _load():
            return MLXEmbeddingEngine(target_id)

        eng = await loop.run_in_executor(mlx_executor, _load)
        embedding_engine = eng
        loaded_embedding_model_id = target_id
        return embedding_engine


async def get_or_load_3d_engine(model_id: Optional[str] = None) -> Any:
    """
    Dynamically retrieves or initializes the MLX 3D Engine.
    Performs mutual unload of text and 2D image diffusion engines to maximize unified memory headroom.
    """
    global three_d_engine, loaded_3d_model_id, mlx_executor
    from tpm_mlx.engine_3d import MLX3DEngine

    target_model = model_id or loaded_3d_model_id or DEFAULT_3D_MODEL

    if three_d_engine is not None and loaded_3d_model_id == target_model:
        return three_d_engine

    async with engine_transition_lock, three_d_loading_lock:
        if three_d_engine is not None and loaded_3d_model_id == target_model:
            return three_d_engine

        # Mutual Unload + Cross-Daemon Coordination + Free-RAM Admission (under advisory lock)
        with cross_daemon_gpu_lock("3d"):
            coordinate_peers_before_load(keep="3d", target_model=target_model)
            _ensure_other_engines_evictable_and_unload(keep="3d", target_model=target_model)

        logger.info(f"Loading 3D engine with model: {target_model}...")

        old_3d = three_d_engine
        three_d_engine = None
        if old_3d is not None and loaded_3d_model_id != target_model:
            try:
                old_3d.unload()
            except Exception:
                pass
            del old_3d
            reclaim_metal_memory()

        def init_3d():
            eng = MLX3DEngine(model_id=target_model)
            eng.load_pipeline(target_model)
            return eng

        loop = asyncio.get_running_loop()
        new_3d_engine = await loop.run_in_executor(mlx_executor, init_3d)
        three_d_engine = new_3d_engine
        loaded_3d_model_id = target_model
        last_completed["3d"] = time.time()
        update_process_title()
        return three_d_engine



async def get_or_load_video_engine(model_id: Optional[str] = None) -> Any:
    """
    Dynamically retrieves or initializes the MLX Video Engine.
    Performs mutual unload of other engines to maximize Unified Memory headroom.
    """
    global video_engine, loaded_video_model_id, mlx_executor
    from tpm_mlx.engine_video import MLXVideoEngine

    target_model = model_id or loaded_video_model_id or DEFAULT_VIDEO_MODEL

    if video_engine is not None and loaded_video_model_id == target_model:
        return video_engine

    async with engine_transition_lock, video_loading_lock:
        if video_engine is not None and loaded_video_model_id == target_model:
            return video_engine

        # Mutual Unload + Cross-Daemon Coordination + Free-RAM Admission (under advisory lock)
        with cross_daemon_gpu_lock("video"):
            coordinate_peers_before_load(keep="video", target_model=target_model)
            _ensure_other_engines_evictable_and_unload(keep="video", target_model=target_model)

        logger.info(f"Loading Video engine with model: {target_model}...")

        old_vid = video_engine
        video_engine = None
        if old_vid is not None and loaded_video_model_id != target_model:
            try:
                old_vid.unload()
            except Exception:
                pass
            del old_vid
            reclaim_metal_memory()

        def init_video():
            eng = MLXVideoEngine(model_id=target_model)
            eng.load_pipeline(target_model)
            return eng

        loop = asyncio.get_running_loop()
        new_video_engine = await loop.run_in_executor(mlx_executor, init_video)
        video_engine = new_video_engine
        loaded_video_model_id = target_model
        last_completed["video"] = time.time()
        update_process_title()
        return video_engine


async def get_or_load_stt_engine(model_id: Optional[str] = None) -> Any:
    """
    Dynamically retrieves or initializes the MLX Audio STT Engine (Whisper).
    Coexists with LLM, Embedding, and TTS engines; evicts only heavy diffusion engines.
    """
    global stt_engine, loaded_stt_model_id, mlx_executor
    from tpm_mlx.audio_engine import MLXSTTEngine

    target_model = model_id or loaded_stt_model_id or DEFAULT_STT_MODEL

    if stt_engine is not None and loaded_stt_model_id == target_model:
        return stt_engine

    async with stt_loading_lock:
        if stt_engine is not None and loaded_stt_model_id == target_model:
            return stt_engine

        # Evict only heavy diffusion engines (preserve LLM, embedding, and TTS coexistence)
        if image_engine is not None and busy_counts.get("image", 0) == 0:
            unload_image_engine()
        if three_d_engine is not None and busy_counts.get("3d", 0) == 0:
            unload_3d_engine()
        if video_engine is not None and busy_counts.get("video", 0) == 0:
            unload_video_engine()

        logger.info(f"Loading Audio STT engine with model: {target_model}...")

        old_stt = stt_engine
        stt_engine = None
        if old_stt is not None and loaded_stt_model_id != target_model:
            try:
                old_stt.unload()
            except Exception:
                pass
            del old_stt
            reclaim_metal_memory()

        def init_stt():
            eng = MLXSTTEngine(model_id=target_model)
            eng.load_pipeline(target_model)
            return eng

        loop = asyncio.get_running_loop()
        new_stt_engine = await loop.run_in_executor(mlx_executor, init_stt)
        stt_engine = new_stt_engine
        loaded_stt_model_id = target_model
        last_completed["audio_stt"] = time.time()
        update_process_title()
        return stt_engine


async def get_or_load_tts_engine(model_id: Optional[str] = None) -> Any:
    """
    Dynamically retrieves or initializes the MLX Audio TTS Engine (Chatterbox / Kokoro).
    Coexists with LLM, Embedding, and STT engines; evicts only heavy diffusion engines.
    """
    global tts_engine, loaded_tts_model_id, mlx_executor
    from tpm_mlx.audio_engine import MLXTTSEngine

    target_model = model_id or loaded_tts_model_id or DEFAULT_TTS_MODEL

    if tts_engine is not None and loaded_tts_model_id == target_model:
        return tts_engine

    async with tts_loading_lock:
        if tts_engine is not None and loaded_tts_model_id == target_model:
            return tts_engine

        # Evict only heavy diffusion engines (preserve LLM, embedding, and STT coexistence)
        if image_engine is not None and busy_counts.get("image", 0) == 0:
            unload_image_engine()
        if three_d_engine is not None and busy_counts.get("3d", 0) == 0:
            unload_3d_engine()
        if video_engine is not None and busy_counts.get("video", 0) == 0:
            unload_video_engine()

        logger.info(f"Loading Audio TTS engine with model: {target_model}...")

        old_tts = tts_engine
        tts_engine = None
        if old_tts is not None and loaded_tts_model_id != target_model:
            try:
                old_tts.unload()
            except Exception:
                pass
            del old_tts
            reclaim_metal_memory()

        def init_tts():
            eng = MLXTTSEngine(model_id=target_model)
            eng.load_pipeline(target_model)
            return eng

        loop = asyncio.get_running_loop()
        new_tts_engine = await loop.run_in_executor(mlx_executor, init_tts)
        tts_engine = new_tts_engine
        loaded_tts_model_id = target_model
        last_completed["audio_tts"] = time.time()
        update_process_title()
        return tts_engine



def get_image_engine() -> Any:
    """Synchronous accessor for active image engine (initializes default if absent)."""
    global image_engine, loaded_image_model_id
    from tpm_mlx.image_engine import MLXImageEngine

    if image_engine is None:
        if engine is not None:
            unload_text_engine()
        if three_d_engine is not None:
            unload_3d_engine()
        if video_engine is not None:
            unload_video_engine()
        image_engine = MLXImageEngine(lazy=False)
        loaded_image_model_id = MLXImageEngine.DEFAULT_MODEL
    return image_engine


def get_3d_engine() -> Any:
    """Synchronous accessor for active 3D engine (initializes default if absent)."""
    global three_d_engine, loaded_3d_model_id
    from tpm_mlx.engine_3d import MLX3DEngine

    if three_d_engine is None:
        if engine is not None:
            unload_text_engine()
        if image_engine is not None:
            unload_image_engine()
        if video_engine is not None:
            unload_video_engine()
        eng = MLX3DEngine(model_id=DEFAULT_3D_MODEL)
        eng.load_pipeline(DEFAULT_3D_MODEL)
        three_d_engine = eng
        loaded_3d_model_id = DEFAULT_3D_MODEL
    return three_d_engine


def get_video_engine() -> Any:
    """Synchronous accessor for active Video engine (initializes default if absent)."""
    global video_engine, loaded_video_model_id
    from tpm_mlx.engine_video import MLXVideoEngine

    if video_engine is None:
        if engine is not None:
            unload_text_engine()
        if image_engine is not None:
            unload_image_engine()
        if three_d_engine is not None:
            unload_3d_engine()
        eng = MLXVideoEngine(model_id=DEFAULT_VIDEO_MODEL)
        eng.load_pipeline(DEFAULT_VIDEO_MODEL)
        video_engine = eng
        loaded_video_model_id = DEFAULT_VIDEO_MODEL
    return video_engine


# Backwards compatibility aliases
_get_or_load_image_engine = get_or_load_image_engine
_load_engine = load_engine
_get_or_load_embedding_engine = get_or_load_embedding_engine
_get_or_load_3d_engine = get_or_load_3d_engine
_get_or_load_video_engine = get_or_load_video_engine
_get_or_load_stt_engine = get_or_load_stt_engine
_get_or_load_tts_engine = get_or_load_tts_engine

