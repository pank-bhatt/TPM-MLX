"""FastAPI routes for Video Generation and AI Video Director endpoints."""

import asyncio
import logging
import time
import uuid
from typing import Dict, List, Optional
from fastapi import APIRouter, HTTPException, Query, status
from fastapi.responses import JSONResponse

from tpm_mlx import state
from tpm_mlx.schemas.video import (
    AddAudioToVideoRequest,
    AddAudioToVideoResponse,
    ChainedDirectorRequest,
    ChainedDirectorResponse,
    CinematographyConfig,
    DirectorTreatment,
    SceneDirectorRequest,
    SceneDirectorResponse,
    TransitionPreviewRequest,
    TransitionPreviewResponse,
    VideoGenerationRequest,
    VideoGenerationResponse,
    VideoTaskStatus,
)
from tpm_mlx.director_video import (
    SceneDirectorPipeline,
    distill_director_treatment,
    SCENE_REGISTRY,
)

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/v1/video", tags=["Video Generation"])

# Thread-safe in-memory task registries for asynchronous jobs
TASKS: Dict[str, VideoTaskStatus] = {}
DIRECTOR_TASKS: Dict[str, SceneDirectorResponse] = {}
CHAINED_TASKS: Dict[str, ChainedDirectorResponse] = {}
DIRECTOR_PIPELINE = SceneDirectorPipeline()


async def _process_video_task(task_id: str, req: VideoGenerationRequest):
    """Executes long-running video generation on dedicated MLX worker."""
    task = TASKS.get(task_id)
    if not task:
        return

    try:
        task.status = "processing"
        logger.info(f"Starting async video generation task {task_id} for prompt='{req.prompt}'")

        eng = await state.get_or_load_video_engine(req.model)
        loop = asyncio.get_running_loop()

        def _run():
            import mlx.core as mx
            mx.set_default_device(mx.gpu)
            with state.active_inference("video"):
                resp = eng.generate(req, task_id=task_id)
                return resp

        response = await loop.run_in_executor(state.mlx_executor, _run)

        task.status = "completed"
        task.progress = 1.0
        task.data = response.data
        task.tpm_metrics = response.tpm_metrics
        logger.info(f"Async video task {task_id} completed successfully in {response.tpm_metrics.generation_time_s}s.")
    except Exception as e:
        logger.error(f"Async video task {task_id} failed: {e}", exc_info=True)
        task.status = "failed"
        task.error = str(e)


async def _process_director_task(task_id: str, req: SceneDirectorRequest):
    """Executes long-running two-stage Director task on dedicated MLX worker."""
    task = DIRECTOR_TASKS.get(task_id)
    if not task:
        return

    try:
        task.status = "processing"
        logger.info(f"Starting async Scene Director task {task_id} for scene='{req.scene_prompt}'")

        def progress_cb(pct: float, stage_msg: str):
            if task_id in DIRECTOR_TASKS:
                DIRECTOR_TASKS[task_id].progress = round(pct, 2)
                DIRECTOR_TASKS[task_id].stage = stage_msg

        final_resp = await DIRECTOR_PIPELINE.execute_scene(req, task_id=task_id, progress_cb=progress_cb)
        DIRECTOR_TASKS[task_id] = final_resp
        logger.info(f"Async Scene Director task {task_id} completed successfully.")
    except Exception as e:
        logger.error(f"Async Scene Director task {task_id} failed: {e}", exc_info=True)
        task.status = "failed"
        task.error = str(e)


async def _process_chained_task(task_id: str, req: ChainedDirectorRequest):
    """Executes long-running multi-shot chained video sequence on dedicated worker."""
    task = CHAINED_TASKS.get(task_id)
    if not task:
        return

    try:
        task.status = "processing"
        logger.info(f"Starting async chained sequence {task_id} for concept '{req.narrative_concept}'")

        def progress_cb(pct: float, stage_msg: str):
            if task_id in CHAINED_TASKS:
                CHAINED_TASKS[task_id].progress = round(pct, 2)

        final_resp = await DIRECTOR_PIPELINE.execute_chained_sequence(req, task_id=task_id, progress_cb=progress_cb)
        CHAINED_TASKS[task_id] = final_resp
        logger.info(f"Async chained task {task_id} completed successfully.")
    except Exception as e:
        logger.error(f"Async chained task {task_id} failed: {e}", exc_info=True)
        task.status = "failed"
        task.error = str(e)


# ---------------------------------------------------------------------------
# Direct Video Generation Endpoints
# ---------------------------------------------------------------------------

@router.post("/generations")
async def generate_video(
    req: VideoGenerationRequest,
    async_mode: Optional[bool] = Query(None, alias="async"),
):
    """Generates an MP4 video from a text prompt or reference image using MLX."""
    is_async = req.async_mode or (async_mode is True)
    if is_async:
        timestamp = int(time.time())
        task_id = f"task_vid_{timestamp}_{uuid.uuid4().hex[:8]}"
        model_str = (req.model or "").lower()
        if req.steps:
            tot_steps = req.steps
        elif "wan2.2" in model_str or "wan22" in model_str or "a14b" in model_str:
            tot_steps = 10
        elif "wan" in model_str or "phantom" in model_str:
            tot_steps = 25
        else:
            tot_steps = 2

        task_status = VideoTaskStatus(
            task_id=task_id,
            status="processing",
            model=req.model,
            progress=0.0,
            current_frame=0,
            total_frames=tot_steps,
            created=timestamp,
            prompt=req.prompt,
        )
        TASKS[task_id] = task_status
        asyncio.create_task(_process_video_task(task_id, req))
        return JSONResponse(
            status_code=status.HTTP_202_ACCEPTED,
            content=task_status.model_dump(),
        )

    # Synchronous execution
    try:
        eng = await state.get_or_load_video_engine(req.model)
        loop = asyncio.get_running_loop()

        def _run_generation():
            import mlx.core as mx
            mx.set_default_device(mx.gpu)
            with state.active_inference("video"):
                resp = eng.generate(req)
                return resp

        response = await loop.run_in_executor(state.mlx_executor, _run_generation)
        return response
    except (state.EngineBusyError, state.MemoryAdmissionError) as be:
        logger.warning(f"Video generation deferred: {be}")
        raise HTTPException(status_code=503, detail=str(be), headers={"Retry-After": "30"})
    except ValueError as ve:
        logger.error(f"Video validation error: {ve}")
        raise HTTPException(status_code=422, detail=str(ve))
    except Exception as e:
        logger.error(f"Video generation error: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=f"Video generation failed: {str(e)}")


@router.post("/generations/async", status_code=status.HTTP_202_ACCEPTED)
async def generate_video_async(req: VideoGenerationRequest):
    """Explicit endpoint to enqueue an asynchronous video generation job."""
    req.async_mode = True
    return await generate_video(req, async_mode=True)


@router.get("/tasks/{task_id}", response_model=VideoTaskStatus)
async def get_video_task(task_id: str) -> VideoTaskStatus:
    """Returns the current status, progress, and video URL of an async video task."""
    if state.video_engine:
        eng_task = state.video_engine.get_task_status(task_id)
        if eng_task:
            return eng_task
    task = TASKS.get(task_id)
    if not task:
        raise HTTPException(status_code=404, detail=f"Video generation task '{task_id}' not found")
    return task


@router.get("/tasks", response_model=List[VideoTaskStatus])
async def list_video_tasks() -> List[VideoTaskStatus]:
    """Lists recent video generation tasks."""
    return list(TASKS.values())


# ---------------------------------------------------------------------------
# AI Video Director & Cinematographer Endpoints
# ---------------------------------------------------------------------------

@router.post("/director/plan", response_model=DirectorTreatment)
async def plan_scene_director(req: SceneDirectorRequest) -> DirectorTreatment:
    """Preview Director breakdown and cinematic prompts before generating."""
    cinema = req.cinematography or CinematographyConfig()
    parent_ctx = SCENE_REGISTRY.get(req.parent_shot_id) if req.parent_shot_id else None
    return distill_director_treatment(req.scene_prompt, cinema, parent_ctx)


def _precheck_async_director_admission(target_model: Optional[str]) -> None:
    """Fails fast with HTTP 503 before returning 202 if a non-video modality holds the GPU or RAM is critically low."""
    for mod in ("text", "image", "3d"):
        cnt = state.busy_counts.get(mod, 0)
        if cnt > 0:
            raise state.EngineBusyError(modality=mod, busy_count=cnt, requested_modality="video")
    # If another video job is already running/queued, allow FIFO queueing behind _pipeline_lock.
    # Credit idle local Metal memory that Mutual Unload will evict before loading the video model.
    if state.busy_counts.get("video", 0) == 0 and not DIRECTOR_PIPELINE._pipeline_lock.locked():
        state._check_memory_admission("video", target_model, credit_idle_active=True)


@router.post("/director/scene")
async def generate_director_scene(
    req: SceneDirectorRequest,
    async_mode: Optional[bool] = Query(None, alias="async"),
):
    """Orchestrates two-stage Scene-to-Video generation via AI Director.

    Stage 1: Generates anchor image keyframe (locks character identity & lighting).
    Stage 2: Animates video kinematics via Phantom-Wan/Wan 4-bit video engine.
    """
    is_async = req.async_mode or (async_mode is True)
    if is_async:
        _precheck_async_director_admission(req.video_model)
        timestamp = int(time.time())
        shot_id = f"task_scene_{timestamp}_{uuid.uuid4().hex[:8]}"
        cinema = req.cinematography or CinematographyConfig()
        treatment = distill_director_treatment(req.scene_prompt, cinema)

        init_resp = SceneDirectorResponse(
            created=timestamp,
            task_id=shot_id,
            model=req.video_model,
            status="processing",
            stage="director_analysis",
            director_treatment=treatment,
            anchor_image_url=req.anchor_image_url,
            progress=0.05,
        )
        DIRECTOR_TASKS[shot_id] = init_resp
        asyncio.create_task(_process_director_task(shot_id, req))
        return JSONResponse(
            status_code=status.HTTP_202_ACCEPTED,
            content=init_resp.model_dump(),
        )

    # Synchronous execution
    try:
        resp = await DIRECTOR_PIPELINE.execute_scene(req)
        return resp
    except (state.EngineBusyError, state.MemoryAdmissionError) as be:
        logger.warning(f"Scene Director deferred: {be}")
        raise HTTPException(status_code=503, detail=str(be), headers={"Retry-After": "30"})
    except ValueError as ve:
        logger.error(f"Scene Director validation error: {ve}")
        raise HTTPException(status_code=422, detail=str(ve))
    except Exception as e:
        logger.error(f"Scene Director generation error: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=f"Scene Director generation failed: {str(e)}")


@router.get("/director/tasks/{task_id}", response_model=SceneDirectorResponse)
async def get_director_task(task_id: str) -> SceneDirectorResponse:
    """Returns the current status, stage progress, anchor image, and video URL of a Director task."""
    task = DIRECTOR_TASKS.get(task_id)
    if not task:
        raise HTTPException(status_code=404, detail=f"Director task '{task_id}' not found")
    return task


@router.get("/director/tasks", response_model=List[SceneDirectorResponse])
async def list_director_tasks() -> List[SceneDirectorResponse]:
    """Lists recent Director scene generation tasks."""
    return list(DIRECTOR_TASKS.values())


@router.post("/director/tasks/{task_id}/cancel")
async def cancel_director_task(task_id: str):
    """Cooperatively cancels a queued or running Scene Director task."""
    task = DIRECTOR_TASKS.get(task_id)
    if not task:
        raise HTTPException(status_code=404, detail=f"Director task '{task_id}' not found")
    if task.status in ("completed", "failed", "cancelled"):
        return JSONResponse(content={"task_id": task_id, "status": task.status, "message": "Task already finished."})
    DIRECTOR_PIPELINE.request_cancel(task_id)
    task.status = "cancelled"
    task.stage = "cancelled"
    return JSONResponse(content={"task_id": task_id, "status": "cancelled", "message": "Cancellation requested (queued jobs stop immediately; active jobs stop at next stage boundary)."})


# ---------------------------------------------------------------------------
# Continuous Multi-Shot Video Chaining Endpoints (10–20+ Seconds)
# ---------------------------------------------------------------------------

@router.post("/director/chain")
async def generate_chained_sequence(
    req: ChainedDirectorRequest,
    async_mode: Optional[bool] = Query(None, alias="async"),
):
    """Executes a multi-shot continuous video sequence (10–20+ seconds) via AI Director chaining."""
    is_async = req.async_mode or (async_mode is True)
    if is_async:
        _precheck_async_director_admission(req.model)
        timestamp = int(time.time())
        chain_id = f"task_chain_{timestamp}_{uuid.uuid4().hex[:8]}"
        init_resp = ChainedDirectorResponse(
            created=timestamp,
            task_id=chain_id,
            status="processing",
            narrative_concept=req.narrative_concept,
            progress=0.01,
        )
        CHAINED_TASKS[chain_id] = init_resp
        asyncio.create_task(_process_chained_task(chain_id, req))
        return JSONResponse(
            status_code=status.HTTP_202_ACCEPTED,
            content=init_resp.model_dump(),
        )

    try:
        resp = await DIRECTOR_PIPELINE.execute_chained_sequence(req)
        return resp
    except (state.EngineBusyError, state.MemoryAdmissionError) as be:
        logger.warning(f"Chained Director deferred: {be}")
        raise HTTPException(status_code=503, detail=str(be), headers={"Retry-After": "30"})
    except ValueError as ve:
        logger.error(f"Chained sequence validation error: {ve}")
        raise HTTPException(status_code=422, detail=str(ve))
    except Exception as e:
        logger.error(f"Chained sequence generation error: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=f"Chained video generation failed: {str(e)}")


@router.get("/director/chain/{task_id}", response_model=ChainedDirectorResponse)
async def get_chained_task(task_id: str) -> ChainedDirectorResponse:
    """Returns the status and video URLs of an asynchronous chained sequence job."""
    task = CHAINED_TASKS.get(task_id)
    if not task:
        raise HTTPException(status_code=404, detail=f"Chained sequence task '{task_id}' not found")
    return task


@router.post("/director/chain/{task_id}/cancel")
async def cancel_chained_task(task_id: str):
    """Cooperatively cancels a queued or running chained Director sequence."""
    task = CHAINED_TASKS.get(task_id)
    if not task:
        raise HTTPException(status_code=404, detail=f"Chained sequence task '{task_id}' not found")
    if task.status in ("completed", "failed", "cancelled"):
        return JSONResponse(content={"task_id": task_id, "status": task.status, "message": "Task already finished."})
    DIRECTOR_PIPELINE.request_cancel(task_id)
    task.status = "cancelled"
    return JSONResponse(content={"task_id": task_id, "status": "cancelled", "message": "Cancellation requested (stops before next shot)."})


@router.post("/director/preview_transition", response_model=TransitionPreviewResponse)
async def preview_transition(req: TransitionPreviewRequest) -> TransitionPreviewResponse:
    """Renders a near-instant preview of a cinematic transition (flash, fade, whip pan) between two clips or images."""
    try:
        resp = DIRECTOR_PIPELINE.preview_transition(req)
        return resp
    except FileNotFoundError as fnfe:
        raise HTTPException(status_code=404, detail=str(fnfe))
    except Exception as e:
        logger.error(f"Transition preview failed: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=f"Transition preview failed: {str(e)}")


@router.post("/director/add_audio", response_model=AddAudioToVideoResponse)
async def add_audio_to_video(req: AddAudioToVideoRequest) -> AddAudioToVideoResponse:
    """Generates (TTS/SFX) or resolves audio and muxes it losslessly onto an existing video."""
    try:
        return await DIRECTOR_PIPELINE.add_audio_to_video(req)
    except FileNotFoundError as fnf:
        raise HTTPException(status_code=404, detail=str(fnf))
    except ValueError as ve:
        raise HTTPException(status_code=422, detail=str(ve))
    except Exception as e:
        logger.error(f"Add audio to video failed: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=f"Add audio failed: {str(e)}")

