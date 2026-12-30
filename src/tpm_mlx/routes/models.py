# Copyright © 2026 TPM-MLX Authors. All rights reserved.

"""
Model catalog inspection and dynamic switching endpoints.
"""

import os
import time
import gc
import asyncio
import logging
from typing import Optional
from fastapi import APIRouter, HTTPException
from fastapi.responses import JSONResponse
import mlx.core as mx

from tpm_mlx import state
from tpm_mlx.schemas.models import LoadModelRequest, LoadImageModelRequest
from tpm_mlx.utils import get_cached_models, get_active_memory_gb

logger = logging.getLogger("tpm-mlx.routes.models")
router = APIRouter(prefix="/v1", tags=["models"])

KNOWN_IMAGE_MODELS = [
    "OsaurusAI/Qwen-Image-2.1-Turbo-mflux-4bit",
    "mlx-community/Qwen-Image-2.1-MLX-4bit",
    "mlx-community/FLUX.2-klein-4B",
    "mlx-community/flux2-klein-9b-4bit",
    "justintime47/Z-Image-Turbo-MLX-Serve-8bit",
    "mlx-community/bonsai-image-ternary-4B-mlx-2bit",
]

KNOWN_3D_MODELS = [
    "apple/FLiTo",
    "dgrauet/hunyuan3d-2.1-mlx",
]

KNOWN_VIDEO_MODELS = [
    "PocketAiHub/Wan2.2-T2V-A14B-MLX",
    "Lightricks/LTX-2",
    "apple/FastFrames-S",
]

KNOWN_STT_MODELS = [
    "mlx-community/whisper-large-v3-turbo",
    "mlx-community/whisper-small-mlx",
]

KNOWN_TTS_MODELS = [
    "mlx-community/chatterbox-multilingual-v3",
]


@router.get("/models")
async def list_models():
    """
    Returns list of loaded models and Hugging Face cached models.
    """
    data = []
    seen_ids = set()

    # 1. Add currently loaded text/vision LLM, image, 3D, or video model if available
    is_curr_video = state.is_video_repo(state.loaded_model_id) if state.loaded_model_id else False
    is_curr_3d = (not is_curr_video) and (state.is_3d_repo(state.loaded_model_id) if state.loaded_model_id else False)
    is_curr_img = (not is_curr_video) and (not is_curr_3d) and (state.is_image_repo(state.loaded_model_id) if state.loaded_model_id else False)
    if state.loaded_model_id:
        seen_ids.add(state.loaded_model_id)
        data.append({
            "id": state.loaded_model_id,
            "object": "model",
            "created": int(time.time()),
            "owned_by": "tpm-mlx",
            "active": True,
            "active_type": "video" if is_curr_video else ("3d" if is_curr_3d else ("image" if is_curr_img else "llm")),
            "is_draft": False,
            "is_image": is_curr_img,
            "is_3d": is_curr_3d,
            "is_video": is_curr_video,
            "backend": "video" if is_curr_video else ("3d" if is_curr_3d else ("image" if is_curr_img else getattr(state.engine, "backend", "llm"))),
            "max_kv_size": getattr(state.engine, "max_kv_size", state.default_max_kv_size),
            "speculation_mode": "none" if (is_curr_img or is_curr_3d or is_curr_video) else getattr(state.engine, "speculation_mode", "none"),
            "has_mtp": False if (is_curr_img or is_curr_3d or is_curr_video) else getattr(state.engine, "has_mtp", False),
            "num_draft_tokens": 0 if (is_curr_img or is_curr_3d or is_curr_video) else getattr(state.engine, "num_draft_tokens", 0),
            "draft_model": None if (is_curr_img or is_curr_3d or is_curr_video) else state.loaded_draft_model_id,
            "status": "ready",
        })

    # Active embedding model if loaded
    if getattr(state, "embedding_engine", None) is not None and getattr(state, "loaded_embedding_model_id", None):
        if state.loaded_embedding_model_id not in seen_ids:
            seen_ids.add(state.loaded_embedding_model_id)
            data.append({
                "id": state.loaded_embedding_model_id,
                "object": "model",
                "created": int(time.time()),
                "owned_by": "tpm-mlx",
                "active": True,
                "active_type": "embedding",
                "is_draft": False,
                "is_image": False,
                "is_3d": False,
                "is_embedding": True,
                "backend": "embeddinggemma2",
                "status": "ready",
            })

    # Active 3D model if loaded
    if getattr(state, "three_d_engine", None) is not None and getattr(state, "loaded_3d_model_id", None):
        if state.loaded_3d_model_id not in seen_ids:
            seen_ids.add(state.loaded_3d_model_id)
            data.append({
                "id": state.loaded_3d_model_id,
                "object": "model",
                "created": int(time.time()),
                "owned_by": "tpm-mlx",
                "active": True,
                "active_type": "3d",
                "is_draft": False,
                "is_image": False,
                "is_3d": True,
                "backend": "flito-mlx" if "flito" in state.loaded_3d_model_id.lower() else "hunyuan3d-2.1",
                "status": "ready",
            })

    # Active Audio STT model if loaded
    if getattr(state, "stt_engine", None) is not None and getattr(state, "loaded_stt_model_id", None):
        if state.loaded_stt_model_id not in seen_ids:
            seen_ids.add(state.loaded_stt_model_id)
            data.append({
                "id": state.loaded_stt_model_id,
                "object": "model",
                "created": int(time.time()),
                "owned_by": "tpm-mlx",
                "active": True,
                "active_type": "audio_stt",
                "is_draft": False,
                "is_image": False,
                "is_3d": False,
                "is_video": False,
                "is_audio": True,
                "audio_type": "stt",
                "backend": "mlx-audio-stt",
                "status": "ready",
            })

    # Active Audio TTS model if loaded
    if getattr(state, "tts_engine", None) is not None and getattr(state, "loaded_tts_model_id", None):
        if state.loaded_tts_model_id not in seen_ids:
            seen_ids.add(state.loaded_tts_model_id)
            data.append({
                "id": state.loaded_tts_model_id,
                "object": "model",
                "created": int(time.time()),
                "owned_by": "tpm-mlx",
                "active": True,
                "active_type": "audio_tts",
                "is_draft": False,
                "is_image": False,
                "is_3d": False,
                "is_video": False,
                "is_audio": True,
                "audio_type": "tts",
                "backend": "mlx-audio-tts",
                "status": "ready",
            })

    # If a model is currently in-flight loading
    if state.is_loading and state.loading_model_id and state.loading_model_id not in seen_ids:
        seen_ids.add(state.loading_model_id)
        data.append({
            "id": state.loading_model_id,
            "object": "model",
            "created": int(time.time()),
            "owned_by": "tpm-mlx",
            "active": False,
            "active_type": "loading",
            "is_draft": False,
            "is_image": state.is_image_repo(state.loading_model_id),
            "backend": "loading",
            "status": "loading",
        })

    # 2. Retrieve verified cached models on disk (offloaded from event loop)
    cached = await asyncio.to_thread(get_cached_models)
    for item in cached:
        repo_id = item["repo_id"]
        if repo_id in seen_ids:
            continue
        seen_ids.add(repo_id)

        # A draft model in cache is ONLY active if currently loaded base model is an LLM with this draft model
        is_active_draft = bool(not is_curr_img and state.loaded_draft_model_id and repo_id == state.loaded_draft_model_id)
        # An image model in cache is ONLY active if it is the currently loaded base model
        is_active_image = bool(is_curr_img and state.loaded_model_id and repo_id == state.loaded_model_id)
        is_3d = item.get("is_3d", False)
        is_active_3d = bool(getattr(state, "three_d_engine", None) is not None and repo_id == getattr(state, "loaded_3d_model_id", None))
        is_video = item.get("is_video", False)
        is_active_video = bool(getattr(state, "video_engine", None) is not None and repo_id == getattr(state, "loaded_video_model_id", None))
        is_embedding = item.get("is_embedding", False)
        is_active_emb = bool(getattr(state, "embedding_engine", None) is not None and repo_id == getattr(state, "loaded_embedding_model_id", None))
        is_audio = item.get("is_audio", False)
        audio_type = item.get("audio_type")
        is_active_stt = bool(getattr(state, "stt_engine", None) is not None and repo_id == getattr(state, "loaded_stt_model_id", None))
        is_active_tts = bool(getattr(state, "tts_engine", None) is not None and repo_id == getattr(state, "loaded_tts_model_id", None))
        is_item_active = is_active_image or is_active_draft or is_active_emb or is_active_3d or is_active_video or is_active_stt or is_active_tts

        data.append({
            "id": repo_id,
            "object": "model",
            "created": int(item["last_modified"]),
            "owned_by": "huggingface",
            "active": is_item_active,
            "active_type": (
                "audio_stt" if is_active_stt
                else ("audio_tts" if is_active_tts
                else ("video" if is_active_video
                else ("3d" if is_active_3d
                else ("embedding" if is_active_emb
                else ("image" if is_active_image
                else ("draft" if is_active_draft else None))))))
            ),
            "is_draft": item.get("is_draft", False),
            "is_image": item.get("is_image", False),
            "is_3d": is_3d,
            "is_video": is_video,
            "is_audio": is_audio,
            "audio_type": audio_type,
            "size_bytes": item.get("size_on_disk", 0),
            "arch": item.get("arch", ""),
            "source": item.get("source", "hf_cache"),
            "local_path": item.get("local_path"),
            "status": "ready" if is_item_active else "cached",
        })

    loading_elapsed = round(time.time() - state.loading_start_time, 1) if (state.is_loading and state.loading_start_time) else None

    return {
        "object": "list",
        "data": data,
        "active_model": state.loaded_model_id,
        "active_draft_model": None if (is_curr_img or is_curr_3d or is_curr_video) else state.loaded_draft_model_id,
        "active_image_model": state.loaded_model_id if is_curr_img else state.loaded_image_model_id,
        "active_embedding_model": getattr(state, "loaded_embedding_model_id", None),
        "active_3d_model": state.loaded_model_id if is_curr_3d else getattr(state, "loaded_3d_model_id", None),
        "active_video_model": state.loaded_model_id if is_curr_video else getattr(state, "loaded_video_model_id", None),
        "active_audio_stt_model": getattr(state, "loaded_stt_model_id", None),
        "active_audio_tts_model": getattr(state, "loaded_tts_model_id", None),
        "speculation_mode": "none" if (is_curr_img or is_curr_3d or is_curr_video) else (getattr(state.engine, "speculation_mode", "none") if state.engine else "none"),
        "has_mtp": False if (is_curr_img or is_curr_3d or is_curr_video) else (getattr(state.engine, "has_mtp", False) if state.engine else False),
        "num_draft_tokens": 0 if (is_curr_img or is_curr_3d or is_curr_video) else (getattr(state.engine, "num_draft_tokens", 0) if state.engine else 0),
        "backend": "video" if is_curr_video else ("3d" if is_curr_3d else ("image" if is_curr_img else (getattr(state.engine, "backend", "llm") if state.engine else "llm"))),
        "is_loading": state.is_loading,
        "loading_model": state.loading_model_id if state.is_loading else None,
        "loading_elapsed_s": loading_elapsed,
        "status": "loading" if state.is_loading else ("ready" if (state.engine or (is_curr_img and state.image_engine) or (is_curr_3d and state.three_d_engine) or (is_curr_video and state.video_engine)) else "idle"),
        "is_standby": os.environ.get("TPM_STANDBY_MODE") == "True",
        "standby_model": os.environ.get("TPM_STANDBY_MODEL"),
        "active_memory_gb": round(get_active_memory_gb(), 2),
    }


@router.post("/load_model")
@router.post("/models/load")
async def load_model_endpoint(req: LoadModelRequest):
    """
    Endpoint to load/switch models dynamically from the playground, Homer, or API.
    Auto-detects image vs text models and routes accordingly.
    Shields background load tasks against client disconnection timeouts.
    """
    if req.model.strip().lower() in ("none", "null", "unload"):
        state.unload_text_engine()
        state.unload_image_engine()
        state.unload_3d_engine()
        state.unload_video_engine()
        return {
            "status": "success",
            "message": "Unloaded all engines from Unified Memory",
            "model": None,
            "draft_model": None,
            "backend": "none",
            "speculation_mode": "none",
            "has_mtp": False,
            "num_draft_tokens": 0,
            "is_image": False,
            "is_3d": False,
            "is_video": False,
            "is_loading": False,
            "active_memory_gb": round(get_active_memory_gb(), 2),
        }

    if state.is_video_repo(req.model):
        await state.get_or_load_video_engine(req.model)
        state.loaded_model_id = req.model
        state.loaded_draft_model_id = None
        return {
            "status": "success",
            "message": f"Successfully loaded Video model {req.model}",
            "model": req.model,
            "draft_model": None,
            "backend": "video",
            "speculation_mode": "none",
            "has_mtp": False,
            "num_draft_tokens": 0,
            "is_image": False,
            "is_3d": False,
            "is_video": True,
            "is_loading": False,
            "active_memory_gb": round(get_active_memory_gb(), 2),
        }

    if state.is_3d_repo(req.model):
        await state.get_or_load_3d_engine(req.model)
        state.loaded_model_id = req.model
        state.loaded_draft_model_id = None
        return {
            "status": "success",
            "message": f"Successfully loaded 3D model {req.model}",
            "model": req.model,
            "draft_model": None,
            "backend": "3d",
            "speculation_mode": "none",
            "has_mtp": False,
            "num_draft_tokens": 0,
            "is_image": False,
            "is_3d": True,
            "is_loading": False,
        }

    if state.is_image_repo(req.model):
        await state.get_or_load_image_engine(req.model)
        state.loaded_model_id = req.model
        state.loaded_draft_model_id = None
        return {
            "status": "success",
            "message": f"Successfully loaded image model {req.model}",
            "model": req.model,
            "draft_model": None,
            "backend": "image",
            "speculation_mode": "none",
            "has_mtp": False,
            "num_draft_tokens": 0,
            "is_image": True,
            "is_3d": False,
            "is_loading": False,
        }

    kv_size = req.max_kv_size or state.default_max_kv_size
    enable_mtp = req.enable_mtp if req.enable_mtp is not None else True
    clean_draft = req.draft_model.strip() if req.draft_model and req.draft_model.strip() else None
    if clean_draft in ("__NONE__", "none", "null", ""):
        clean_draft = None
    elif clean_draft in ("__AUTO__", "auto") or (clean_draft is None and enable_mtp):
        clean_base = req.model.lower().replace("-4bit", "").replace("-8bit", "").replace("-bf16", "").replace("-fp16", "").replace("-it", "")
        clean_base_tag = clean_base.split("/")[-1]
        candidates = []
        for m in await asyncio.to_thread(get_cached_models):
            if m.get("is_draft"):
                m_id = m["repo_id"]
                m_lower = m_id.lower()
                m_tag = m_lower.split("/")[-1].replace("-4bit", "").replace("-8bit", "").replace("-bf16", "").replace("-fp16", "").replace("-it", "")
                m_without_spec = m_tag.replace("-mtp", "").replace("-assistant", "").replace("_mtp", "").replace("_assistant", "")
                if m_without_spec == clean_base_tag or (clean_base_tag in m_tag and ("mtp" in m_tag or "assistant" in m_tag)):
                    candidates.append(m_id)
        if candidates:
            if "gemma" in req.model.lower():
                bf16_cand = [c for c in candidates if "bf16" in c.lower()]
                clean_draft = bf16_cand[0] if bf16_cand else candidates[0]
            else:
                clean_draft = candidates[0]
            logger.info(f"Auto-paired base model {req.model} with companion draft assistant {clean_draft}")
        else:
            clean_draft = None

    # De-duplicate: attach to existing task if same model is currently loading
    if state.is_loading and state.loading_model_id == req.model and state.loading_task and not state.loading_task.done():
        load_task = state.loading_task
    else:
        load_coro = state.load_engine(
            model_id=req.model,
            max_kv_size=kv_size,
            draft_model=clean_draft,
            enable_mtp=enable_mtp,
            num_draft_tokens=req.num_draft_tokens,
        )
        load_task = asyncio.create_task(load_coro)
        state.loading_task = load_task

    if req.async_load:
        return {
            "status": "loading",
            "message": f"Model {req.model} is loading in the background.",
            "model": req.model,
            "draft_model": clean_draft,
            "is_loading": True,
        }

    try:
        # Shield the load_task so client disconnect/timeout (e.g. 30s mobile socket timeout)
        # does not cancel background model allocation and assignment to state.engine
        await asyncio.shield(load_task)
        return {
            "status": "success",
            "message": f"Successfully loaded model {req.model}",
            "model": req.model,
            "draft_model": state.loaded_draft_model_id,
            "backend": state.engine.backend if state.engine else "llm",
            "speculation_mode": state.engine.speculation_mode if state.engine else "none",
            "has_mtp": state.engine.has_mtp if state.engine else False,
            "num_draft_tokens": state.engine.num_draft_tokens if state.engine else 0,
            "is_image": False,
            "is_loading": False,
        }
    except asyncio.CancelledError:
        logger.warning(f"Client disconnected/timed out while loading {req.model}; task will continue in background.")
        raise HTTPException(
            status_code=499,
            detail=f"Client disconnected; model {req.model} is continuing to load in background."
        )
    except (state.EngineBusyError, state.MemoryAdmissionError):
        raise
    except Exception as e:
        logger.error(f"Error loading model {req.model}: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@router.post("/load_image_model")
async def load_image_model_endpoint(req: LoadImageModelRequest):
    """Dynamically loads or switches the active image generation model."""
    await state.get_or_load_image_engine(req.model)
    return JSONResponse(content={"status": "ok", "loaded_image_model": req.model})


@router.post("/unload")
async def unload_models_endpoint(req: Optional[dict] = None):
    """Explicitly evicts active idle models from Unified Memory.

    Accepts optional {"modality": "all" | "3d" | "image" | "video" | "text" | "embedding" | "audio" | "stt" | "tts"}.
    Defaults to 'all'.
    """
    modality = (req or {}).get("modality", "all").lower() if req else "all"
    initial_mem = get_active_memory_gb()
    loop = asyncio.get_running_loop()

    unloaded = []
    if modality in ("all", "3d") and state.three_d_engine is not None:
        if state.busy_counts.get("3d", 0) > 0:
            raise HTTPException(status_code=409, detail="Cannot unload 3D engine while generation is actively running.")
        async with state.three_d_loading_lock:
            await loop.run_in_executor(state.mlx_executor, state.unload_3d_engine)
            unloaded.append("3d")

    if modality in ("all", "image") and state.image_engine is not None:
        if state.busy_counts.get("image", 0) > 0:
            raise HTTPException(status_code=409, detail="Cannot unload image engine while generation is actively running.")
        async with state.image_loading_lock:
            await loop.run_in_executor(state.mlx_executor, state.unload_image_engine)
            unloaded.append("image")

    if modality in ("all", "video") and state.video_engine is not None:
        if state.busy_counts.get("video", 0) > 0:
            raise HTTPException(status_code=409, detail="Cannot unload video engine while generation is actively running.")
        async with state.video_loading_lock:
            await loop.run_in_executor(state.mlx_executor, state.unload_video_engine)
            unloaded.append("video")

    if modality in ("all", "text") and state.engine is not None:
        if state.busy_counts.get("text", 0) > 0:
            raise HTTPException(status_code=409, detail="Cannot unload text engine while generation is actively running.")
        async with state.model_loading_lock:
            await loop.run_in_executor(state.mlx_executor, state.unload_text_engine)
            unloaded.append("text")

    if modality in ("all", "embedding") and state.embedding_engine is not None:
        if state.busy_counts.get("embedding", 0) > 0:
            raise HTTPException(status_code=409, detail="Cannot unload embedding engine while generation is actively running.")
        async with state.embedding_loading_lock:
            await loop.run_in_executor(state.mlx_executor, state.unload_embedding_engine)
            unloaded.append("embedding")

    if modality in ("all", "audio", "stt") and state.stt_engine is not None:
        if state.busy_counts.get("audio_stt", 0) > 0:
            raise HTTPException(status_code=409, detail="Cannot unload STT engine while transcription is actively running.")
        async with state.stt_loading_lock:
            await loop.run_in_executor(state.mlx_executor, state.unload_stt_engine)
            unloaded.append("stt")

    if modality in ("all", "audio", "tts") and state.tts_engine is not None:
        if state.busy_counts.get("audio_tts", 0) > 0:
            raise HTTPException(status_code=409, detail="Cannot unload TTS engine while speech synthesis is actively running.")
        async with state.tts_loading_lock:
            await loop.run_in_executor(state.mlx_executor, state.unload_tts_engine)
            unloaded.append("tts")

    final_mem = get_active_memory_gb()
    freed_gb = max(0.0, initial_mem - final_mem)

    return JSONResponse(content={
        "status": "success",
        "unloaded": unloaded,
        "initial_memory_gb": round(initial_mem, 2),
        "active_memory_gb": round(final_mem, 2),
        "freed_memory_gb": round(freed_gb, 2),
    })


@router.get("/status")
async def get_daemon_status():
    """Returns server port, PID, process title, loaded models, busy counts, and memory telemetry."""
    from tpm_mlx.utils import get_available_memory_gb, get_process_rss_gb, update_process_title
    port = int(os.environ.get("TPM_PORT", "2505"))
    active_models = {
        "text": state.loaded_model_id,
        "image": state.loaded_image_model_id or (getattr(state.image_engine, "model_id", None) if state.image_engine else None),
        "video": state.loaded_video_model_id or (getattr(state.video_engine, "model_id", None) if state.video_engine else None),
        "3d": state.loaded_3d_model_id or (getattr(state.three_d_engine, "model_id", None) if state.three_d_engine else None),
        "embedding": getattr(state.embedding_engine, "model_path", None) if state.embedding_engine else None,
        "stt": getattr(state, "loaded_stt_model_id", None) if state.stt_engine else None,
        "tts": getattr(state, "loaded_tts_model_id", None) if state.tts_engine else None,
    }
    avail_gb = get_available_memory_gb()
    cur_title = update_process_title(port=port)
    return JSONResponse(content={
        "status": "healthy",
        "port": port,
        "pid": os.getpid(),
        "process_title": cur_title,
        "active_models": active_models,
        "busy_counts": dict(state.busy_counts),
        "is_loading": bool(state.is_loading),
        "active_memory_gb": round(get_active_memory_gb(), 2),
        "rss_gb": round(get_process_rss_gb(), 2),
        "available_memory_gb": round(avail_gb, 2) if avail_gb is not None else None,
    })

