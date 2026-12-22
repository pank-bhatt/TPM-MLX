# Copyright © 2026 TPM-MLX Authors. All rights reserved.

"""
OpenAI-compatible Audio endpoints:
  - POST /v1/audio/transcriptions  (Whisper via mlx-audio, or Gemma 4 via mlx-vlm)
  - POST /v1/audio/translations    (Whisper translate -> English)
  - POST /v1/audio/speech          (Chatterbox / Kokoro TTS via mlx-audio)
  - POST /v1/audio/models/load
  - POST /v1/audio/models/unload
"""

import asyncio
import base64
import io
import os
import time
from pathlib import Path
from typing import Any, List, Optional

from fastapi import APIRouter, File, Form, HTTPException, UploadFile
from fastapi.responses import JSONResponse, PlainTextResponse, StreamingResponse

from tpm_mlx import state
from tpm_mlx.audio_engine import (
    MAX_AUDIO_UPLOAD_BYTES,
    decode_audio_to_pcm16k,
    decode_audio_to_pcm16k_sync,
    encode_audio_bytes,
    pcm_to_int16_bytes,
)
from tpm_mlx.schemas.audio import (
    LoadAudioModelRequest,
    SfxRequest,
    SpeechRequest,
    TranscriptionResponse,
    TranscriptionSegment,
    UnloadAudioModelRequest,
)
from tpm_mlx.utils import get_logger

logger = get_logger("routes.audio")
router = APIRouter(prefix="/v1/audio", tags=["audio"])


def _is_multimodal_vlm_model(model_id: Optional[str]) -> bool:
    """Returns True when model_id explicitly targets a multimodal audio VLM (e.g. Gemma 4) rather than Whisper."""
    if not model_id:
        return False
    lower = model_id.lower()
    if state.is_stt_repo(model_id):
        return False
    return "gemma-4" in lower or "gemma4" in lower


def _resolve_ref_audio(ref_audio: Optional[str]) -> Optional[Any]:
    """Resolves optional ref_audio (base64, data URI, or filename strictly inside state.audio_dir)."""
    if not ref_audio:
        return None
    if ref_audio.startswith("data:audio") and "," in ref_audio:
        header, b64_data = ref_audio.split(",", 1)
        fmt = header.split("audio/", 1)[1].split(";", 1)[0] if "audio/" in header else "wav"
        raw = base64.b64decode(b64_data)
        pcm, _ = decode_audio_to_pcm16k_sync(raw, fmt_hint=fmt)
        return pcm

    # Check if it's a safe file path inside state.static_dir / state.audio_dir
    static_root = state.static_dir.resolve()
    candidates = [state.audio_dir / ref_audio, Path(ref_audio)]
    for cand in candidates:
        try:
            resolved = cand.resolve()
            if resolved.is_relative_to(static_root) and resolved.is_file():
                return str(resolved)
        except Exception:
            continue

    # Otherwise attempt base64 decode
    try:
        raw = base64.b64decode(ref_audio, validate=True)
        pcm, _ = decode_audio_to_pcm16k_sync(raw, fmt_hint="wav")
        return pcm
    except Exception:
        raise HTTPException(
            status_code=400,
            detail="Invalid ref_audio: must be base64 audio, a data:audio URI, or a file inside static/audio.",
        )


async def _ensure_vlm_engine_for_audio(target_model: str):
    """Ensures state.engine is loaded with target_model (reusing standby/auto-load pattern)."""
    current_engine = state.engine
    if current_engine is not None and state.loaded_model_id == target_model:
        return current_engine

    if state.is_loading and state.loading_task and not state.loading_task.done():
        try:
            await asyncio.wait_for(asyncio.shield(state.loading_task), timeout=30.0)
        except Exception as wait_err:
            logger.warning(f"Wait for in-flight model load finished with: {wait_err}")
        if state.engine is not None and state.loaded_model_id == target_model:
            return state.engine

    kv_size = int(os.environ.get("TPM_MAX_KV_SIZE", str(state.default_max_kv_size)))
    enable_mtp = os.environ.get("TPM_ENABLE_MTP", "True").lower() == "true"
    num_draft = int(os.environ.get("TPM_NUM_DRAFT_TOKENS")) if os.environ.get("TPM_NUM_DRAFT_TOKENS") else None

    load_coro = state.load_engine(
        model_id=target_model,
        max_kv_size=kv_size,
        draft_model=None,
        enable_mtp=enable_mtp,
        num_draft_tokens=num_draft,
    )
    load_task = asyncio.create_task(load_coro)
    state.loading_task = load_task
    try:
        await asyncio.shield(load_task)
    except (state.EngineBusyError, state.MemoryAdmissionError):
        raise
    except Exception as load_err:
        raise HTTPException(status_code=500, detail=f"Failed to load multimodal model '{target_model}': {load_err}")
    return state.engine


async def _run_audio_stt(
    file: UploadFile,
    model: Optional[str],
    language: Optional[str],
    prompt: Optional[str],
    response_format: str,
    temperature: float,
    task: str,
    timestamp_granularities: Optional[List[str]] = None,
):
    raw_bytes = await file.read()
    if len(raw_bytes) > MAX_AUDIO_UPLOAD_BYTES:
        raise HTTPException(
            status_code=413,
            detail=f"Audio upload exceeds maximum allowed size of {MAX_AUDIO_UPLOAD_BYTES // (1024 * 1024)} MB.",
        )
    if not raw_bytes:
        raise HTTPException(status_code=400, detail="Uploaded audio file is empty.")

    fmt_hint = Path(file.filename or "").suffix.lstrip(".") or None
    try:
        audio_pcm, duration = await decode_audio_to_pcm16k(raw_bytes, fmt_hint=fmt_hint)
    except ValueError as ve:
        raise HTTPException(status_code=400, detail=str(ve))

    loop = asyncio.get_running_loop()
    target_model = (model or "").strip() or state.DEFAULT_STT_MODEL

    if _is_multimodal_vlm_model(target_model):
        current_engine = await _ensure_vlm_engine_for_audio(target_model)
        if task == "translate":
            instruction = "Translate the spoken audio verbatim into English. Output ONLY the translated English text."
        else:
            instruction = "Transcribe the speech verbatim. Preserve proper names and punctuation. Output ONLY the transcript text."
        if language:
            instruction += f" Source language hint: {language}."
        if prompt:
            instruction += f" Vocabulary/proper names hint: {prompt}."

        def _run_vlm():
            t0 = time.perf_counter()
            with state.active_inference("text"):
                parts = []
                for resp in current_engine.generate_stream(
                    prompt=instruction,
                    max_tokens=1024,
                    temperature=temperature,
                    show_reasoning=False,
                    audios=[audio_pcm],
                ):
                    if resp.text:
                        parts.append(resp.text)
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            return "".join(parts).strip(), round(elapsed_ms, 2)

        text, inference_ms = await loop.run_in_executor(state.mlx_executor, _run_vlm)
        result = {
            "text": text,
            "language": language,
            "segments": [],
            "inference_ms": inference_ms,
        }
    else:
        stt_eng = await state.get_or_load_stt_engine(target_model)
        want_word_ts = bool(
            timestamp_granularities and any(g.lower() == "word" for g in timestamp_granularities)
        )

        def _run_stt():
            with state.active_inference("audio_stt"):
                return stt_eng.transcribe(
                    audio_pcm=audio_pcm,
                    language=language,
                    prompt=prompt,
                    task=task,
                    temperature=temperature,
                    word_timestamps=want_word_ts,
                )

        result = await loop.run_in_executor(state.mlx_executor, _run_stt)

    fmt = (response_format or "json").strip().lower()
    if fmt == "text":
        return PlainTextResponse(content=result["text"])
    if fmt == "verbose_json":
        segs = [
            TranscriptionSegment(**s) if isinstance(s, dict) else s
            for s in (result.get("segments") or [])
        ]
        payload = TranscriptionResponse(
            text=result["text"],
            task=task,
            language=result.get("language"),
            duration=round(duration, 3),
            segments=segs,
            inference_ms=result.get("inference_ms"),
        )
        return JSONResponse(content=payload.model_dump())

    return JSONResponse(content={"text": result["text"]})


@router.post("/transcriptions")
async def create_transcription(
    file: UploadFile = File(...),
    model: Optional[str] = Form(default=None),
    language: Optional[str] = Form(default=None),
    prompt: Optional[str] = Form(default=None),
    response_format: str = Form(default="json"),
    temperature: float = Form(default=0.0),
    timestamp_granularities: Optional[List[str]] = Form(default=None, alias="timestamp_granularities[]"),
):
    """OpenAI-compatible Speech-to-Text endpoint (Whisper via mlx-audio or Gemma 4 via mlx-vlm)."""
    return await _run_audio_stt(
        file=file,
        model=model,
        language=language,
        prompt=prompt,
        response_format=response_format,
        temperature=temperature,
        task="transcribe",
        timestamp_granularities=timestamp_granularities,
    )


@router.post("/translations")
async def create_translation(
    file: UploadFile = File(...),
    model: Optional[str] = Form(default=None),
    prompt: Optional[str] = Form(default=None),
    response_format: str = Form(default="json"),
    temperature: float = Form(default=0.0),
):
    """OpenAI-compatible Speech Translation endpoint (outputs English text)."""
    return await _run_audio_stt(
        file=file,
        model=model,
        language=None,
        prompt=prompt,
        response_format=response_format,
        temperature=temperature,
        task="translate",
    )


@router.post("/speech")
async def create_speech(req: SpeechRequest):
    """OpenAI-compatible Text-to-Speech endpoint (Chatterbox / Kokoro via mlx-audio)."""
    fmt = (req.response_format or "mp3").strip().lower()
    if fmt not in ("wav", "mp3", "pcm", "flac", "opus"):
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported response_format '{req.response_format}'. Supported: wav, mp3, pcm, flac, opus.",
        )

    ref_audio = _resolve_ref_audio(req.ref_audio)
    tts_eng = await state.get_or_load_tts_engine(req.model)
    loop = asyncio.get_running_loop()

    if fmt == "pcm":
        def _stream_chunks():
            with state.active_inference("audio_tts"):
                out_chunks = []
                for pcm_chunk, _sr in tts_eng.synthesize_stream(
                    text=req.input,
                    voice=req.voice,
                    speed=req.speed,
                    lang_code=req.lang_code,
                    ref_audio=ref_audio,
                    exaggeration=req.exaggeration,
                ):
                    out_chunks.append(pcm_to_int16_bytes(pcm_chunk))
                return out_chunks

        t0 = time.perf_counter()
        chunks = await loop.run_in_executor(state.mlx_executor, _stream_chunks)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        async def _iter_pcm():
            for c in chunks:
                yield c

        return StreamingResponse(
            _iter_pcm(),
            media_type="audio/pcm",
            headers={"X-Inference-Ms": str(round(elapsed_ms, 2))},
        )

    def _run_tts():
        with state.active_inference("audio_tts"):
            return tts_eng.synthesize(
                text=req.input,
                voice=req.voice,
                speed=req.speed,
                lang_code=req.lang_code,
                ref_audio=ref_audio,
                exaggeration=req.exaggeration,
            )

    try:
        pcm, sr, inference_ms = await loop.run_in_executor(state.mlx_executor, _run_tts)
    except ValueError as ve:
        raise HTTPException(status_code=400, detail=str(ve))
    try:
        audio_bytes, mime = await asyncio.to_thread(encode_audio_bytes, pcm, sr, fmt)
    except Exception as enc_err:
        logger.error(f"Audio encoding failed ({fmt}): {enc_err}", exc_info=True)
        raise HTTPException(status_code=500, detail=f"Failed to encode audio as '{fmt}': {enc_err}")

    return StreamingResponse(
        io.BytesIO(audio_bytes),
        media_type=mime,
        headers={
            "X-Inference-Ms": str(inference_ms),
            "X-Sample-Rate": str(sr),
        },
    )


@router.post("/sfx")
async def create_sfx(req: SfxRequest):
    """Generates standalone SFX or ambient audio via Stable Audio 3 Small (mlx-audio)."""
    fmt = (req.response_format or "wav").strip().lower()
    if fmt not in ("wav", "mp3", "flac", "opus"):
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported response_format '{req.response_format}'. Supported: wav, mp3, flac, opus.",
        )

    from tpm_mlx.audio_engine import MLXSFXEngine

    loop = asyncio.get_running_loop()

    def _run_sfx():
        eng = MLXSFXEngine(model_id=req.model or MLXSFXEngine.DEFAULT_MODEL)
        try:
            with state.active_inference("audio_tts"):
                return eng.generate(
                    prompt=req.prompt,
                    duration=req.duration,
                    steps=req.steps,
                    seed=req.seed,
                    cfg_scale=req.cfg_scale,
                )
        finally:
            eng.unload()

    try:
        pcm, sr, inference_ms = await loop.run_in_executor(state.mlx_executor, _run_sfx)
    except ValueError as ve:
        raise HTTPException(status_code=400, detail=str(ve))
    except Exception as e:
        logger.error(f"SFX generation failed: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=f"SFX generation failed: {e}")

    try:
        audio_bytes, mime = await asyncio.to_thread(encode_audio_bytes, pcm, sr, fmt)
    except Exception as enc_err:
        logger.error(f"SFX encoding failed ({fmt}): {enc_err}", exc_info=True)
        raise HTTPException(status_code=500, detail=f"Failed to encode SFX as '{fmt}': {enc_err}")

    return StreamingResponse(
        io.BytesIO(audio_bytes),
        media_type=mime,
        headers={
            "X-Inference-Ms": str(inference_ms),
            "X-Sample-Rate": str(sr),
        },
    )


@router.post("/models/load")
async def load_audio_model(req: LoadAudioModelRequest):
    """Explicitly loads an STT or TTS model into Unified Memory."""
    mod = (req.modality or "stt").strip().lower()
    if mod == "stt":
        await state.get_or_load_stt_engine(req.model_id)
        return JSONResponse(content={"status": "ok", "modality": "stt", "loaded_model": req.model_id})
    if mod == "tts":
        await state.get_or_load_tts_engine(req.model_id)
        return JSONResponse(content={"status": "ok", "modality": "tts", "loaded_model": req.model_id})
    raise HTTPException(status_code=400, detail="modality must be 'stt' or 'tts'.")


@router.post("/models/unload")
async def unload_audio_model(req: UnloadAudioModelRequest):
    """Explicitly unloads STT and/or TTS engines from Unified Memory."""
    mod = (req.modality or "all").strip().lower()
    if mod not in ("stt", "tts", "all"):
        raise HTTPException(status_code=400, detail="modality must be 'stt', 'tts', or 'all'.")

    loop = asyncio.get_running_loop()
    unloaded: List[str] = []

    if mod in ("stt", "all") and state.stt_engine is not None:
        if state.busy_counts.get("audio_stt", 0) > 0:
            raise HTTPException(status_code=409, detail="Cannot unload STT engine while transcription is actively running.")
        async with state.stt_loading_lock:
            await loop.run_in_executor(state.mlx_executor, state.unload_stt_engine)
            unloaded.append("stt")

    if mod in ("tts", "all") and state.tts_engine is not None:
        if state.busy_counts.get("audio_tts", 0) > 0:
            raise HTTPException(status_code=409, detail="Cannot unload TTS engine while speech synthesis is actively running.")
        async with state.tts_loading_lock:
            await loop.run_in_executor(state.mlx_executor, state.unload_tts_engine)
            unloaded.append("tts")

    return JSONResponse(content={"status": "success", "unloaded": unloaded})
