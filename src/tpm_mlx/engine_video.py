"""MLX Video Inference Engine.

Orchestrates FastFrames-S autoregressive causal video generation,
Wan 2.1 4-bit T2V, and Phantom-Wan Subject-to-Video generation
with strict unified memory bounds and MP4 video encoding.
"""

from __future__ import annotations

import gc
import logging
import math
import os
import time
import uuid
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple, Union

import mlx.core as mx
import numpy as np

from tpm_mlx.diffusion_video import (
    FastFramesPipeline,
    FastFramesConfig,
    FF_S,
    Wan21Pipeline,
    Wan22Pipeline,
    LTX2Pipeline,
)
from tpm_mlx.schemas.video import (
    VideoGenerationRequest,
    VideoGenerationResponse,
    VideoItem,
    VideoMetrics,
    VideoTaskStatus,
)
from tpm_mlx.utils import configure_metal_memory, get_active_memory_gb, reclaim_metal_memory

logger = logging.getLogger(__name__)

# Configure Metal cache ceiling to avoid unbounded buffer accumulation during video diffusion
configure_metal_memory()


DEFAULT_VIDEO_MODEL_ID = "PocketAiHub/Wan2.2-T2V-A14B-MLX"
FASTFRAMES_REPO = "mlx-community/FastFrames-S-bf16-mlx"
PHANTOM_REPO = "mlx-community/Phantom-Wan-1.3B"
WAN22_REPO = "PocketAiHub/Wan2.2-T2V-A14B-MLX"
LTX2_REPO = "Lightricks/LTX-2"
LTX25_REPO = "dgrauet/ltx-2.5-mlx-q4"

# LightX2V 4-step rank-64 LoRA pair (dynamic bf16 merge).
# Override via TPM_LIGHTX2V_LORA_DIR, TPM_EXTRA_MODELS_DIRS, or Hugging Face cache.
DEFAULT_LIGHTX2V_LORA_DIR: Optional[Path] = None
LIGHTX2V_T2V_HIGH = "wan2.2_t2v_A14b_high_noise_lora_rank64_lightx2v_4step_1217.safetensors"
LIGHTX2V_T2V_LOW = "wan2.2_t2v_A14b_low_noise_lora_rank64_lightx2v_4step_1217.safetensors"


def resolve_lightx2v_lora_pair() -> Tuple[Optional[Path], Optional[Path]]:
    """Resolves the LightX2V 4-step rank-64 LoRA pair portably.

    Search order:
      1. Explicit DEFAULT_LIGHTX2V_LORA_DIR override (if set in code/tests)
      2. TPM_LIGHTX2V_LORA_DIR environment variable
      3. Directories configured via TPM_EXTRA_MODELS_DIRS (direct or Wan2.2-Distill-Loras/)
      4. Local Hugging Face cache for lightx2v/Wan2.2-Distill-Loras
    """
    candidates: List[Path] = []
    if DEFAULT_LIGHTX2V_LORA_DIR is not None:
        candidates.append(Path(DEFAULT_LIGHTX2V_LORA_DIR))

    env_lora_dir = os.environ.get("TPM_LIGHTX2V_LORA_DIR", "").strip()
    if env_lora_dir:
        candidates.append(Path(env_lora_dir).expanduser())

    extra_dirs = os.environ.get("TPM_EXTRA_MODELS_DIRS", "").strip()
    if extra_dirs:
        for raw in extra_dirs.split(":"):
            raw = raw.strip()
            if raw:
                base = Path(raw).expanduser()
                candidates.append(base / "Wan2.2-Distill-Loras")
                candidates.append(base)

    hf_cache = Path.home() / ".cache/huggingface/hub/models--lightx2v--Wan2.2-Distill-Loras/snapshots"
    if hf_cache.exists():
        for snap in sorted(hf_cache.glob("*")):
            if snap.is_dir():
                candidates.append(snap)

    for folder in candidates:
        try:
            l_high = folder / LIGHTX2V_T2V_HIGH
            l_low = folder / LIGHTX2V_T2V_LOW
            if l_high.exists() and l_low.exists():
                return l_high, l_low
        except (PermissionError, OSError):
            continue
    return None, None

RESOLUTION_PRESETS: Dict[str, Tuple[int, int]] = {
    "preview": (640, 368),
    "360p": (640, 368),
    "480p": (832, 480),
    "wide": (832, 480),
    "720p": (1280, 720),
    "1080p": (1920, 1024),
    "portrait": (480, 832),
    "portrait_720p": (720, 1280),
    "portrait_1080p": (1024, 1920),
    "square": (512, 512),
}


def is_wan22_model(model_name: Optional[str]) -> bool:
    """Checks whether model name refers to Wan2.2 MoE."""
    if not model_name:
        return False
    lower = model_name.lower()
    return "wan2.2" in lower or "wan22" in lower or "wan-2.2" in lower or "a14b" in lower


def is_wan_model(model_name: Optional[str]) -> bool:
    """Checks whether model name refers to Wan2.1 or Phantom-Wan."""
    if not model_name:
        return False
    lower = model_name.lower()
    return "wan" in lower or "phantom" in lower


def is_ltx2_model(model_name: Optional[str]) -> bool:
    """Checks whether model name refers to LTX-2."""
    if not model_name:
        return False
    return "ltx" in model_name.lower()


def _parse_loras(raw_loras: Optional[List[Dict[str, Any]]]) -> Optional[List[Tuple[str, float]]]:
    """Converts API LoRA dicts [{'path': str, 'strength': float}] to (path, strength) tuples."""
    if not raw_loras:
        return None
    parsed: List[Tuple[str, float]] = []
    for item in raw_loras:
        if isinstance(item, dict) and item.get("path"):
            parsed.append((str(item["path"]), float(item.get("strength", 1.0))))
        elif isinstance(item, (list, tuple)) and len(item) >= 1:
            parsed.append((str(item[0]), float(item[1]) if len(item) > 1 else 1.0))
    return parsed or None


class MLXVideoEngine:
    """Central inference orchestrator for Video generation on Apple Silicon."""

    def __init__(
        self,
        model_id: str = DEFAULT_VIDEO_MODEL_ID,
        config: FastFramesConfig = FF_S,
    ):
        self.model_id = model_id
        self.config = config
        self.pipeline: Optional[FastFramesPipeline] = None
        self.wan_pipeline: Optional[Wan21Pipeline] = None
        self.wan22_pipeline: Optional[Wan22Pipeline] = None
        self.ltx2_pipeline: Optional[LTX2Pipeline] = None
        self.tasks: Dict[str, VideoTaskStatus] = {}

    @property
    def is_loaded(self) -> bool:
        return (
            self.pipeline is not None
            or self.wan_pipeline is not None
            or self.wan22_pipeline is not None
            or self.ltx2_pipeline is not None
        )

    def _resolve_weights(self, target_model: str) -> Path:
        """Finds or downloads the required FastFrames-S safetensors directory."""
        if "FASTFRAMES_MLX_WEIGHTS" in os.environ:
            p = Path(os.environ["FASTFRAMES_MLX_WEIGHTS"])
            if p.exists():
                return p

        # 1. Check mlx-community FastFrames snapshot
        mlx_cache = Path.home() / ".cache/huggingface/hub/models--mlx-community--FastFrames-S-bf16-mlx/snapshots"
        if mlx_cache.exists():
            for s in mlx_cache.glob("*"):
                if (s / "dit.safetensors").exists():
                    return s

        # 2. Check apple snapshot
        apple_cache = Path.home() / ".cache/huggingface/hub/models--apple--FastFrames-S/snapshots"
        if apple_cache.exists():
            for s in apple_cache.glob("*/fastframes-s"):
                if (s / "dit.safetensors").exists():
                    return s

        from huggingface_hub import snapshot_download
        logger.info(f"Downloading FastFrames-S weights from {FASTFRAMES_REPO}...")
        return Path(snapshot_download(
            FASTFRAMES_REPO,
            allow_patterns=["dit.safetensors", "kv_refiner.safetensors", "pixel_decoder.safetensors", "umt5_xxl.safetensors"]
        ))

    def load_pipeline(self, model_id: Optional[str] = None) -> None:
        """Loads video pipeline models into Apple Silicon Unified Memory."""
        target_model = model_id or self.model_id
        if self.is_loaded and self.model_id == target_model:
            return

        self.unload()
        logger.info(f"Loading Video pipeline from '{target_model}' on MLX...")
        t_start = time.perf_counter()

        if is_ltx2_model(target_model):
            self.ltx2_pipeline = LTX2Pipeline(model_repo=target_model)
            self.model_id = target_model
            elapsed = time.perf_counter() - t_start
            logger.info(f"LTX-2 Video+Audio pipeline initialized in {elapsed:.2f}s.")
        elif is_wan22_model(target_model):
            local_dir = target_model if Path(target_model).exists() else None
            self.wan22_pipeline = Wan22Pipeline(model_dir=local_dir)
            self.model_id = target_model
            elapsed = time.perf_counter() - t_start
            logger.info(f"Wan2.2 14B Dual-Model pipeline initialized in {elapsed:.2f}s (model_dir={local_dir or 'hf_cache'}).")
        elif is_wan_model(target_model):
            model_type = "phantom" if "phantom" in target_model.lower() else "t2v"
            self.wan_pipeline = Wan21Pipeline(model_type=model_type)
            self.model_id = target_model
            elapsed = time.perf_counter() - t_start
            logger.info(f"Wan 4-bit video pipeline loaded in {elapsed:.2f}s.")
        else:
            weights_dir = self._resolve_weights(target_model)
            self.pipeline = FastFramesPipeline(
                weights_dir=weights_dir,
                config=self.config,
                num_frames=81,
            )
            self.model_id = target_model
            elapsed = time.perf_counter() - t_start
            logger.info(f"FastFrames video pipeline loaded in {elapsed:.2f}s from {weights_dir}.")

    def unload(self) -> None:
        """Releases video pipeline models and flushes Metal cache."""
        if self.pipeline is not None:
            del self.pipeline
            self.pipeline = None
        if self.wan_pipeline is not None:
            del self.wan_pipeline
            self.wan_pipeline = None
        if self.wan22_pipeline is not None:
            del self.wan22_pipeline
            self.wan22_pipeline = None
        if self.ltx2_pipeline is not None:
            del self.ltx2_pipeline
            self.ltx2_pipeline = None

        gc.collect()
        reclaim_metal_memory()
        logger.info("Video Engine unloaded and Metal memory cache cleared.")

    def generate(
        self,
        req: VideoGenerationRequest,
        output_dir: Optional[Union[str, Path]] = None,
        task_id: Optional[str] = None,
    ) -> VideoGenerationResponse:
        """Generates an MP4 video from a text prompt or anchor reference image."""
        target_model = req.model or self.model_id
        if not self.is_loaded or self.model_id != target_model:
            self.load_pipeline(target_model)

        from tpm_mlx import state
        target_dir = Path(output_dir) if output_dir else state.videos_dir
        target_dir.mkdir(parents=True, exist_ok=True)

        vid_id = task_id or f"vid_{int(time.time())}_{uuid.uuid4().hex[:8]}"
        output_mp4 = target_dir / f"{vid_id}.mp4"

        t_start = time.perf_counter()
        
        # Resolution resolution: presets override width/height if specified
        width = req.width
        height = req.height
        if req.resolution and req.resolution.lower() in RESOLUTION_PRESETS:
            width, height = RESOLUTION_PRESETS[req.resolution.lower()]

        # Resolve any user-supplied image references (/images/..., data URI, local path)
        from tpm_mlx.diffusion_video.image_io import compute_auto_aspect_size, resolve_input_image_path

        resolved_image_path: Optional[str] = None
        if req.image_url:
            img_p, _ = resolve_input_image_path(str(req.image_url))
            resolved_image_path = str(img_p)

        resolved_end_image_path: Optional[str] = None
        if getattr(req, "end_image_url", None):
            end_p, _ = resolve_input_image_path(str(req.end_image_url))
            resolved_end_image_path = str(end_p)

        if resolved_image_path and bool(getattr(req, "auto_aspect", True)):
            div = 64 if is_ltx2_model(target_model) else 32
            new_w, new_h = compute_auto_aspect_size(resolved_image_path, width, height, divisor=div)
            if (new_w, new_h) != (width, height):
                logger.info(f"auto_aspect: adjusted video size {width}x{height} -> {new_w}x{new_h} from input image.")
                width, height = new_w, new_h

        preset_mode = (getattr(req, "preset", None) or "").strip().lower()
        is_fast_preset = preset_mode == "fast" or "4step" in (target_model or "").lower()

        if req.steps:
            total_steps = req.steps
        elif is_ltx2_model(target_model):
            p_mode = (getattr(req, "pipeline_mode", "distilled") or "distilled").lower()
            total_steps = 30 if p_mode == "dev" else 8
        elif is_wan22_model(target_model):
            total_steps = 4 if is_fast_preset else 10
        elif is_wan_model(target_model):
            total_steps = 25
        else:
            total_steps = 2

        if req.guidance_scale is not None:
            guidance_scale = (req.guidance_scale, req.guidance_scale)
        elif is_fast_preset:
            guidance_scale = (1.0, 1.0)
        else:
            guidance_scale = (3.0, 4.0)

        resolved_shift = getattr(req, "shift", None)
        if resolved_shift is None and is_fast_preset and is_wan22_model(target_model):
            resolved_shift = 5.0

        if task_id:
            if task_id not in self.tasks:
                self.tasks[task_id] = VideoTaskStatus(
                    task_id=task_id,
                    status="processing",
                    model=target_model,
                    progress=0.0,
                    current_frame=0,
                    total_frames=total_steps,
                    created=int(time.time()),
                    prompt=req.prompt,
                )
            else:
                self.tasks[task_id].status = "processing"
                self.tasks[task_id].total_frames = total_steps

        def progress_cb(current_step: int, total_s: int):
            if task_id and task_id in self.tasks:
                self.tasks[task_id].current_frame = current_step
                self.tasks[task_id].progress = round(current_step / total_s, 3)

        # Dispatch execution
        reported_peak_gb = 0.0
        total_out_frames = req.num_frames
        out_width, out_height = width, height

        if is_ltx2_model(target_model) or self.ltx2_pipeline is not None:
            ltx = self.ltx2_pipeline or LTX2Pipeline(model_repo=target_model)
            parsed_loras = _parse_loras(getattr(req, "loras", None))
            lora_path = parsed_loras[0][0] if parsed_loras else None
            lora_strength = parsed_loras[0][1] if parsed_loras else 1.0
            meta = ltx.generate(
                prompt=req.prompt,
                output_path=output_mp4,
                negative_prompt=getattr(req, "negative_prompt", None),
                width=width,
                height=height,
                num_frames=req.num_frames,
                steps=req.steps if req.steps is not None else total_steps,
                cfg_scale=float(req.guidance_scale) if req.guidance_scale is not None else 3.0,
                fps=req.fps,
                seed=req.seed,
                image=resolved_image_path,
                end_image=resolved_end_image_path,
                image_strength=float(getattr(req, "image_strength", 1.0)),
                image_binding=str(getattr(req, "image_binding", "auto") or "auto"),
                audio=bool(getattr(req, "audio", True)),
                pipeline_mode=getattr(req, "pipeline_mode", "distilled") or "distilled",
                lora_path=lora_path,
                lora_strength=lora_strength,
                spatial_upscaler=getattr(req, "spatial_upscaler", None),
                low_ram=bool(getattr(req, "low_ram", True)),
                tile_frames=int(getattr(req, "tile_frames", 1) or 1),
                tile_spatial=int(getattr(req, "tile_spatial", 1) or 1),
                tile_overlap=int(getattr(req, "tile_overlap", 4) or 4),
            )
            total_out_frames = int(meta.get("num_frames", req.num_frames))
            out_width = int(meta.get("width", width))
            out_height = int(meta.get("height", height))
            reported_peak_gb = float(meta.get("peak_memory_gb", 0.0) or getattr(ltx, "last_peak_memory_gb", 0.0))
        elif is_wan22_model(target_model) or self.wan22_pipeline is not None:
            wan22 = self.wan22_pipeline or Wan22Pipeline()
            eff_loras = _parse_loras(getattr(req, "loras", None))
            eff_loras_high = _parse_loras(getattr(req, "loras_high", None))
            eff_loras_low = _parse_loras(getattr(req, "loras_low", None))

            # Fast 4-step preset: dynamically attach LightX2V rank-64 LoRAs (bf16 merge)
            if is_fast_preset and not eff_loras and not eff_loras_high and not eff_loras_low:
                if "4step" not in str(wan22.paths.get("root", "")).lower():
                    l_high, l_low = resolve_lightx2v_lora_pair()
                    if l_high is not None and l_low is not None:
                        eff_loras_high = [(str(l_high), 1.0)]
                        eff_loras_low = [(str(l_low), 1.0)]
                        logger.info(f"Fast Preset: Auto-attaching LightX2V 4-step LoRAs from '{l_high.parent}' (dynamic bf16 merge)...")
                    else:
                        logger.warning(
                            "Fast Preset requested, but LightX2V 4-step LoRAs were not found. "
                            "Set TPM_LIGHTX2V_LORA_DIR or download lightx2v/Wan2.2-Distill-Loras into HF cache."
                        )

            logger.info(
                f"Executing Wan2.2 14B Dual-Model {'I2V' if req.image_url else 'T2V'} generation: {width}x{height}, "
                f"{req.num_frames} frames, {total_steps} steps, cfg={guidance_scale}, shift={resolved_shift}, "
                f"preset={preset_mode or 'default'}..."
            )
            profile_mode = getattr(req, "profile", "performance") or "performance"
            frames_uint8 = wan22.generate_t2v(
                prompt=req.prompt,
                negative_prompt=getattr(req, "negative_prompt", None),
                num_frames=req.num_frames,
                width=width,
                height=height,
                steps=total_steps,
                shift=resolved_shift,
                guide_scale=guidance_scale,
                seed=req.seed,
                profile=profile_mode,
                image_path=resolved_image_path,
                loras=eff_loras,
                loras_high=eff_loras_high,
                loras_low=eff_loras_low,
                callback=lambda cur, tot, desc="": progress_cb(cur, tot),
            )
            total_out_frames = len(frames_uint8)
            reported_peak_gb = float(getattr(wan22, "last_peak_memory_gb", 0.0))
            import imageio
            imageio.mimsave(str(output_mp4), list(frames_uint8), fps=req.fps, quality=8)
        elif is_wan_model(target_model) or self.wan_pipeline is not None:
            wan = self.wan_pipeline or Wan21Pipeline()
            # Reference image check
            ref_imgs = []
            if resolved_image_path:
                ref_imgs.append(resolved_image_path)
            if req.reference_images:
                for ref in req.reference_images:
                    rp, _ = resolve_input_image_path(str(ref))
                    ref_imgs.append(str(rp))

            if ref_imgs:
                logger.info(f"Executing Phantom-Wan Subject-to-Video generation with {len(ref_imgs)} reference(s)...")
                frames_uint8 = wan.generate_s2v(
                    prompt=req.prompt,
                    ref_images=ref_imgs,
                    num_frames=req.num_frames,
                    width=req.width,
                    height=req.height,
                    steps=total_steps,
                    seed=req.seed,
                    callback=progress_cb,
                )
            else:
                logger.info(f"Executing Wan2.1 Text-to-Video generation ({total_steps} steps)...")
                frames_uint8 = wan.generate_t2v(
                    prompt=req.prompt,
                    num_frames=req.num_frames,
                    width=req.width,
                    height=req.height,
                    steps=total_steps,
                    seed=req.seed,
                    callback=progress_cb,
                )

            total_out_frames = len(frames_uint8)
            # Export via imageio
            import imageio
            imageio.mimsave(str(output_mp4), list(frames_uint8), fps=req.fps, quality=8)
        else:
            # FastFrames-S 2-step autoregressive generation
            frames_uint8 = self.pipeline.generate(
                prompt=req.prompt,
                num_frames=req.num_frames,
                fps=req.fps,
                seed=req.seed,
                callback=progress_cb,
            )
            total_out_frames = len(frames_uint8)
            self.pipeline.export_video(frames_uint8, str(output_mp4), fps=req.fps)

        elapsed = time.perf_counter() - t_start
        fps_gen = total_out_frames / max(elapsed, 0.001)
        # Capture peak memory BEFORE reclaim_metal_memory() resets it
        peak_mem = reported_peak_gb if reported_peak_gb > 0.0 else get_active_memory_gb()

        video_url = f"/videos/{output_mp4.name}"
        metrics = VideoMetrics(
            generation_time_s=round(elapsed, 2),
            fps_generated=round(fps_gen, 2),
            total_frames=total_out_frames,
            peak_memory_gb=round(peak_mem, 2),
            resolution=f"{out_width}x{out_height}",
            model=target_model,
        )
        item = VideoItem(video_url=video_url)

        res = VideoGenerationResponse(
            created=int(time.time()),
            model=target_model,
            data=[item],
            tpm_metrics=metrics,
        )

        if task_id and task_id in self.tasks:
            self.tasks[task_id].status = "completed"
            self.tasks[task_id].progress = 1.0
            self.tasks[task_id].data = [item]
            self.tasks[task_id].tpm_metrics = metrics

        reclaim_metal_memory()
        return res

    def get_task_status(self, task_id: str) -> Optional[VideoTaskStatus]:
        """Retrieves async task status by ID."""
        return self.tasks.get(task_id)
