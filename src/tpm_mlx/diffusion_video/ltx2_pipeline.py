# Copyright © 2026 TPM-MLX Authors. All rights reserved.

"""Native Apple Silicon LTX-2 / LTX-2.3 / LTX-2.5 Video + Synchronized Audio Pipeline.

Supports two native MLX backends:
  1. Primary (`ltx_pipelines_mlx` / `dgrauet/ltx-2-mlx`):
     - LTX-2.5 & LTX-2.3 22B Distilled two-stage (8 + 3 steps) and Dev two-stage / HQ
     - Native synchronized audio + video muxing
     - Block streaming (`low_ram=True`) keeping 384p at ~13.7 GB and 720p at ~25.5 GB Metal
     - Automatic modality tiling (`tile_frames`, `tile_spatial`) for >6.5s clips and 1080p
     - Image-to-Video (I2V) and First-Last-Frame (FLF2V) conditioning
  2. Legacy fallback (`mlx_video.models.ltx_2`):
     - Preserved for older LTX-2.0 checkpoints (`Lightricks/LTX-2`) or environments
       without `ltx-pipelines-mlx` installed.
"""

from __future__ import annotations

import gc
import importlib.util
import os
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import mlx.core as mx

from tpm_mlx.utils import get_logger, reclaim_metal_memory

logger = get_logger("diffusion_video.ltx2_pipeline")

DEFAULT_LTX2_REPO = "dgrauet/ltx-2.5-mlx-q4"
DEFAULT_LTX2_GEMMA_REPO = "mlx-community/gemma-3-12b-it-4bit"


def has_ltx_pipelines_mlx() -> bool:
    """Returns True when `ltx_pipelines_mlx` (`dgrauet/ltx-2-mlx`) is installed."""
    return importlib.util.find_spec("ltx_pipelines_mlx") is not None


def resolve_ltx2_model_path(model_repo: str) -> str:
    """Resolves a local LTX-2.3 / LTX-2.5 pack directory when available on disk.

    Search order:
      1. Direct filesystem path if `model_repo` exists locally
      2. `TPM_LTX_MODEL_DIR` environment variable (when set and matching or default)
      3. Directories in `TPM_EXTRA_MODELS_DIRS` (colon-separated) matching the repo's
         basename (e.g. `ltx-2.5-mlx-q4`) or direct pack folder
      4. Original `model_repo` string (resolved via Hugging Face Hub by the backend)
    """
    if not model_repo:
        return DEFAULT_LTX2_REPO

    direct = Path(model_repo).expanduser()
    if direct.exists():
        return str(direct)

    repo_basename = model_repo.rstrip("/").split("/")[-1]

    env_dir = os.environ.get("TPM_LTX_MODEL_DIR", "").strip()
    if env_dir:
        p = Path(env_dir).expanduser()
        if p.exists():
            if p.name.lower() == repo_basename.lower() or model_repo == DEFAULT_LTX2_REPO:
                return str(p)
            sub = p / repo_basename
            if sub.exists():
                return str(sub)

    extra_dirs = os.environ.get("TPM_EXTRA_MODELS_DIRS", "").strip()
    if extra_dirs:
        for raw in extra_dirs.split(":"):
            raw = raw.strip()
            if not raw:
                continue
            base = Path(raw).expanduser()
            try:
                candidate = base / repo_basename
                if candidate.exists() and (
                    (candidate / "split_model.json").exists()
                    or (candidate / "config.json").exists()
                ):
                    return str(candidate)
            except (PermissionError, OSError):
                continue

    return model_repo


def _is_ltx23_or_25_target(model_path_or_repo: str) -> bool:
    """Determines whether a target repo/path should use the `ltx_pipelines_mlx` backend."""
    lower = (model_path_or_repo or "").lower()
    if any(tag in lower for tag in ("2.5", "2.3", "ltx-2.5", "ltx-2.3", "ltx25", "ltx23", "dgrauet/")):
        return True
    p = Path(model_path_or_repo).expanduser()
    try:
        if p.is_dir() and ((p / "split_model.json").exists() or (p / "embedded_config.json").exists()):
            return True
    except (PermissionError, OSError):
        pass
    return False


def align_ltx2_dimensions(
    width: int,
    height: int,
    num_frames: int,
    two_stage: bool = False,
) -> Tuple[int, int, int]:
    """Aligns width/height and frame count to LTX-2 / LTX-2.5 latent grid constraints.

    - `two_stage=True` (LTX-2.3/2.5 distilled / two-stage): multiples of 64.
    - `two_stage=False` (legacy single-stage / mlx_video): multiples of 32.
    - `num_frames`: nearest `8*k + 1` (minimum 9).
    """
    divisor = 64 if two_stage else 32
    w = max(divisor, (int(width) // divisor) * divisor)
    h = max(divisor, (int(height) // divisor) * divisor)
    nf = max(0, (int(num_frames) - 1 + 4) // 8) * 8 + 1
    return w, h, nf


def _build_tile_count(
    width: int,
    height: int,
    num_frames: int,
    tile_frames: int = 1,
    tile_spatial: int = 1,
    tile_overlap: int = 4,
):
    """Builds a `TileCountConfig` only when explicitly requested by the caller.

    Modality attention tiling (`tile_spatial > 1` or `tile_frames > 1`) splits global
    self-attention and can introduce subject duplication or temporal seams, so it is
    strictly opt-in. Longer clips (`>121` frames) use causal `extend()` instead, and
    `ltx-2-mlx` automatically tiles the VAE decode under its 32 GB budget.
    """
    eff_frames = max(1, int(tile_frames))
    eff_spatial = max(1, int(tile_spatial))

    if eff_frames <= 1 and eff_spatial <= 1:
        return None

    from ltx_core_mlx.model.video_vae.tiling import DimensionTilingConfig, TileCountConfig

    ov = max(0, int(tile_overlap))
    return TileCountConfig(
        frames=DimensionTilingConfig(num_tiles=eff_frames, overlap=ov if eff_frames > 1 else 0),
        height=DimensionTilingConfig(num_tiles=eff_spatial, overlap=ov if eff_spatial > 1 else 0),
        width=DimensionTilingConfig(num_tiles=eff_spatial, overlap=ov if eff_spatial > 1 else 0),
    )


class LTX2Pipeline:
    """Sovereign LTX-2 / LTX-2.3 / LTX-2.5 wrapper with strict memory telemetry."""

    def __init__(
        self,
        model_repo: str = DEFAULT_LTX2_REPO,
        text_encoder_repo: Optional[str] = None,
    ):
        self.model_repo = resolve_ltx2_model_path(model_repo)
        self.text_encoder_repo = text_encoder_repo
        self.last_peak_memory_gb: float = 0.0
        self.backend = (
            "ltx_pipelines_mlx"
            if (has_ltx_pipelines_mlx() and _is_ltx23_or_25_target(self.model_repo))
            else "mlx_video"
        )
        logger.info(
            f"Initialized LTX-2 pipeline wrapper (repo='{self.model_repo}', backend='{self.backend}')."
        )

    def _generate_ltx_pipelines(
        self,
        *,
        prompt: str,
        output_path: Path,
        negative_prompt: Optional[str],
        width: int,
        height: int,
        num_frames: int,
        steps: Optional[int],
        cfg_scale: float,
        fps: int,
        seed: int,
        image: Optional[str],
        end_image: Optional[str],
        image_strength: float = 1.0,
        image_binding: str = "auto",
        audio: bool,
        pipeline_mode: str,
        lora_path: Optional[str],
        lora_strength: float,
        low_ram: bool,
        tile_frames: int,
        tile_spatial: int,
        tile_overlap: int,
    ) -> Dict[str, Any]:
        """Executes LTX-2.3 / LTX-2.5 via `ltx_pipelines_mlx` with block streaming & cleanup."""
        from ltx_pipelines_mlx.utils.args import ImageConditioningInput, image_conditioning_input

        mode_clean = (pipeline_mode or "distilled").strip().lower()
        w, h, nf = align_ltx2_dimensions(width, height, num_frames, two_stage=True)

        # For long distilled clips (>121 frames / >5s) without explicit temporal tiling,
        # generate a clean 121f untiled base and causally extend in <=9-latent-frame hops
        # (25-frame / 1.04s causal video+audio carry) to preserve motion & direction continuity.
        max_base_frames = 121
        if mode_clean == "distilled" and nf > max_base_frames and int(tile_frames) <= 1 and not end_image:
            base_tmp = output_path.with_name(f".{output_path.stem}_base{output_path.suffix}")
            cur_tmp: Optional[Path] = base_tmp
            peak_gb = 0.0
            try:
                base_info = self._generate_ltx_pipelines(
                    prompt=prompt,
                    output_path=base_tmp,
                    negative_prompt=negative_prompt,
                    width=w,
                    height=h,
                    num_frames=max_base_frames,
                    steps=steps,
                    cfg_scale=cfg_scale,
                    fps=fps,
                    seed=seed,
                    image=image,
                    end_image=None,
                    image_strength=image_strength,
                    image_binding=image_binding,
                    audio=audio,
                    pipeline_mode=mode_clean,
                    lora_path=lora_path,
                    lora_strength=lora_strength,
                    low_ram=low_ram,
                    tile_frames=1,
                    tile_spatial=tile_spatial,
                    tile_overlap=tile_overlap,
                )
                peak_gb = max(peak_gb, self.last_peak_memory_gb)
                cur_frames = max_base_frames
                hop_idx = 0
                while cur_frames < nf:
                    hop_idx += 1
                    remaining_latent = max(1, (nf - cur_frames + 7) // 8)
                    step_latent = min(9, remaining_latent)
                    next_frames = cur_frames + step_latent * 8
                    is_last = next_frames >= nf
                    hop_out = output_path if is_last else output_path.with_name(
                        f".{output_path.stem}_hop{hop_idx}{output_path.suffix}"
                    )
                    ext_meta = self.extend(
                        prompt=prompt,
                        video_path=cur_tmp,
                        output_path=hop_out,
                        extend_frames=step_latent,
                        seed=seed + hop_idx,
                        low_ram=low_ram,
                        audio=audio,
                    )
                    peak_gb = max(peak_gb, float(ext_meta.get("peak_memory_gb", 0.0)))
                    if cur_tmp and cur_tmp != output_path and cur_tmp.exists():
                        cur_tmp.unlink(missing_ok=True)
                    cur_tmp = hop_out
                    cur_frames = next_frames
                self.last_peak_memory_gb = peak_gb
                return {
                    "width": w,
                    "height": h,
                    "num_frames": cur_frames,
                    "steps": base_info["steps"],
                    "pipeline_mode": f"{mode_clean}+extend",
                    "backend": self.backend,
                }
            finally:
                if cur_tmp and cur_tmp != output_path and cur_tmp.exists():
                    cur_tmp.unlink(missing_ok=True)
                if base_tmp.exists() and base_tmp != output_path:
                    base_tmp.unlink(missing_ok=True)

        tile_cfg = _build_tile_count(
            w, h, nf, tile_frames=tile_frames, tile_spatial=tile_spatial, tile_overlap=tile_overlap
        )

        gemma_id = self.text_encoder_repo or DEFAULT_LTX2_GEMMA_REPO
        images: List[Any] = []
        binding_clean = (image_binding or "auto").strip().lower()
        if binding_clean not in ("auto", "replace", "guide"):
            binding_clean = "auto"
        eff_strength = max(0.1, min(1.0, float(image_strength)))
        if image:
            images.append(
                image_conditioning_input(
                    str(image),
                    0,
                    eff_strength,
                    binding_mode=binding_clean,
                )
            )
        if end_image:
            images.append(ImageConditioningInput.at(str(end_image), nf - 1, 1.0))

        pipe = None
        try:
            if mode_clean in ("two_stages_hq", "hq"):
                from ltx_pipelines_mlx.ti2vid_two_stages_hq import TI2VidTwoStagesHQPipeline

                pipe = TI2VidTwoStagesHQPipeline(
                    model_dir=self.model_repo,
                    gemma_model_id=gemma_id,
                    low_memory=True,
                    low_ram_streaming=bool(low_ram),
                    tile_count=tile_cfg,
                )
                resolved_steps = steps if steps is not None else 15
            elif mode_clean in ("dev", "two_stage", "two_stages"):
                from ltx_pipelines_mlx.ti2vid_two_stages import TI2VidTwoStagesPipeline

                pipe = TI2VidTwoStagesPipeline(
                    model_dir=self.model_repo,
                    gemma_model_id=gemma_id,
                    low_memory=True,
                    low_ram_streaming=bool(low_ram),
                    tile_count=tile_cfg,
                )
                resolved_steps = steps if steps is not None else 30
            else:
                from ltx_pipelines_mlx.distilled import DistilledPipeline

                pipe = DistilledPipeline(
                    model_dir=self.model_repo,
                    gemma_model_id=gemma_id,
                    low_memory=True,
                    low_ram_streaming=bool(low_ram),
                    tile_count=tile_cfg,
                )
                resolved_steps = steps if steps is not None else 8

            pipe.verbose = False
            pipe.generate_audio = bool(audio)
            if lora_path:
                pipe._pending_loras = [(str(lora_path), float(lora_strength))]

            gen_kwargs: Dict[str, Any] = {
                "prompt": prompt,
                "output_path": str(output_path),
                "height": h,
                "width": w,
                "num_frames": nf,
                "frame_rate": float(fps),
                "seed": int(seed),
            }
            if images:
                gen_kwargs["images"] = images

            if mode_clean in ("dev", "two_stage", "two_stages", "two_stages_hq", "hq"):
                gen_kwargs["stage1_steps"] = int(resolved_steps)
                gen_kwargs["cfg_scale"] = float(cfg_scale)
                if negative_prompt:
                    gen_kwargs["negative_prompt"] = negative_prompt
            elif steps is not None and steps != 8:
                gen_kwargs["stage1_steps"] = int(steps)

            logger.info(
                f"Starting LTX-2.x ({self.backend}) synthesis: {w}x{h}, {nf} frames @ {fps}fps, "
                f"mode={mode_clean}, steps={resolved_steps}, audio={audio}, low_ram={low_ram}, "
                f"tiling={'on' if tile_cfg else 'off'}, i2v={bool(image)} "
                f"(binding={binding_clean}, strength={eff_strength:.2f}), flf2v={bool(image and end_image)}"
            )

            pipe.generate_and_save(**gen_kwargs)

            try:
                self.last_peak_memory_gb = mx.get_peak_memory() / 1e9
            except Exception:
                self.last_peak_memory_gb = 0.0

            return {
                "width": w,
                "height": h,
                "num_frames": nf,
                "steps": resolved_steps,
                "pipeline_mode": mode_clean,
                "backend": self.backend,
            }
        finally:
            if pipe is not None:
                del pipe
            gc.collect()
            gc.collect()
            reclaim_metal_memory()

    def extend(
        self,
        prompt: str,
        video_path: Union[str, Path],
        output_path: Union[str, Path],
        extend_frames: int = 6,
        seed: int = 42,
        low_ram: bool = True,
        audio: bool = True,
    ) -> Dict[str, Any]:
        """Causally extends an existing LTX-2.3 / LTX-2.5 clip using `ExtendDistilledPipeline`.

        Carries the source clip's last 25 frames (4 latent frames / ~1.04s) of video + audio
        latent pinned at index 0 in both stages, denoising only the new continuation window
        with full global attention (no modality tiling seams).
        """
        if self.backend != "ltx_pipelines_mlx":
            raise RuntimeError("extend() requires the `ltx_pipelines_mlx` backend (LTX-2.3 / LTX-2.5).")

        from ltx_core_mlx.utils.memory import aggressive_cleanup
        from ltx_pipelines_mlx.extend_distilled import ExtendDistilledPipeline

        out_p = Path(output_path)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        gemma_id = self.text_encoder_repo or DEFAULT_LTX2_GEMMA_REPO

        try:
            mx.reset_peak_memory()
        except Exception:
            pass

        t0 = time.perf_counter()
        pipe = None
        try:
            pipe = ExtendDistilledPipeline(
                model_dir=self.model_repo,
                gemma_model_id=gemma_id,
                low_memory=True,
                low_ram_streaming=bool(low_ram),
            )
            pipe.verbose = False
            pipe.generate_audio = bool(audio)

            logger.info(
                f"Extending LTX-2.x clip '{video_path}' by +{extend_frames} latent frames "
                f"(+{extend_frames * 8} pixel frames, low_ram={low_ram}, seed={seed})..."
            )
            video_latent, audio_latent = pipe.extend_from_video(
                prompt=prompt,
                video_path=str(video_path),
                extend_frames=int(extend_frames),
                seed=int(seed),
            )

            # Free DiT + text encoder before decoding (matches ltx-2-mlx CLI memory policy)
            if getattr(pipe, "low_memory", True):
                pipe.dit = None
                pipe.text_encoder = None
                pipe.feature_extractor = None
                pipe._loaded = False
                aggressive_cleanup()

            fps = pipe.source_frame_rate or 24.0
            pipe._load_decoders()
            pipe._decode_and_save_video(video_latent, audio_latent, str(out_p), frame_rate=fps)

            try:
                peak_gb = mx.get_peak_memory() / 1e9
            except Exception:
                peak_gb = 0.0
            self.last_peak_memory_gb = peak_gb

            elapsed = time.perf_counter() - t0
            logger.info(
                f"LTX-2.x extend complete in {elapsed:.2f}s -> {out_p} (peak={peak_gb:.2f} GB)."
            )
            return {
                "output_path": str(out_p),
                "extend_latent_frames": int(extend_frames),
                "added_pixel_frames": int(extend_frames) * 8,
                "fps": fps,
                "generation_time_s": round(elapsed, 2),
                "peak_memory_gb": round(peak_gb, 2),
            }
        finally:
            if pipe is not None:
                del pipe
            gc.collect()
            gc.collect()
            reclaim_metal_memory()

    def generate(
        self,
        prompt: str,
        output_path: Union[str, Path],
        negative_prompt: Optional[str] = None,
        width: int = 768,
        height: int = 512,
        num_frames: int = 97,
        steps: Optional[int] = None,
        cfg_scale: float = 3.0,
        fps: int = 24,
        seed: Optional[int] = None,
        image: Optional[str] = None,
        end_image: Optional[str] = None,
        image_strength: float = 1.0,
        image_binding: str = "auto",
        audio: bool = True,
        pipeline_mode: str = "distilled",
        lora_path: Optional[str] = None,
        lora_strength: float = 1.0,
        spatial_upscaler: Optional[str] = None,
        tiling: str = "auto",
        low_ram: bool = True,
        tile_frames: int = 1,
        tile_spatial: int = 1,
        tile_overlap: int = 4,
    ) -> Dict[str, Any]:
        """Executes LTX-2 / LTX-2.3 / LTX-2.5 video (+ optional synchronized audio) generation."""
        from tpm_mlx.diffusion_video.image_io import resolve_input_image_path

        resolved_image: Optional[str] = None
        if image:
            resolved_p, _ = resolve_input_image_path(str(image))
            resolved_image = str(resolved_p)

        resolved_end_image: Optional[str] = None
        if end_image:
            resolved_end_p, _ = resolve_input_image_path(str(end_image))
            resolved_end_image = str(resolved_end_p)

        out_p = Path(output_path)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        resolved_seed = seed if (seed is not None and seed >= 0) else 42

        try:
            mx.reset_peak_memory()
        except Exception:
            pass
        self.last_peak_memory_gb = 0.0

        t0 = time.perf_counter()

        if self.backend == "ltx_pipelines_mlx":
            info = self._generate_ltx_pipelines(
                prompt=prompt,
                output_path=out_p,
                negative_prompt=negative_prompt,
                width=width,
                height=height,
                num_frames=num_frames,
                steps=steps,
                cfg_scale=cfg_scale,
                fps=fps,
                seed=resolved_seed,
                image=resolved_image,
                end_image=resolved_end_image,
                image_strength=image_strength,
                image_binding=image_binding,
                audio=audio,
                pipeline_mode=pipeline_mode,
                lora_path=lora_path,
                lora_strength=lora_strength,
                low_ram=low_ram,
                tile_frames=tile_frames,
                tile_spatial=tile_spatial,
                tile_overlap=tile_overlap,
            )
            elapsed = time.perf_counter() - t0
            logger.info(
                f"LTX-2.x synthesis complete in {elapsed:.2f}s -> {out_p} "
                f"(peak={self.last_peak_memory_gb:.2f} GB)."
            )
            return {
                "output_path": str(out_p),
                "width": info["width"],
                "height": info["height"],
                "num_frames": info["num_frames"],
                "fps": int(fps),
                "audio_enabled": bool(audio),
                "pipeline_mode": info["pipeline_mode"],
                "steps": info["steps"],
                "backend": info["backend"],
                "generation_time_s": round(elapsed, 2),
                "peak_memory_gb": round(self.last_peak_memory_gb, 2),
            }

        # Legacy `mlx_video.models.ltx_2` path (LTX-2.0)
        from mlx_video.models.ltx_2 import generate as ltx_gen

        w, h, nf = align_ltx2_dimensions(width, height, num_frames, two_stage=False)
        mode_clean = (pipeline_mode or "distilled").strip().lower()
        if mode_clean == "dev":
            p_type = ltx_gen.PipelineType.DEV
            resolved_steps = steps if steps is not None else 30
        else:
            p_type = ltx_gen.PipelineType.DISTILLED
            resolved_steps = steps if steps is not None else 8

        logger.info(
            f"Starting LTX-2 (mlx_video) synthesis: {w}x{h}, {nf} frames @ {fps}fps, "
            f"mode={mode_clean}, steps={resolved_steps}, audio={audio}, "
            f"i2v={bool(image)}, flf2v={bool(image and end_image)}"
        )

        gen_kwargs: Dict[str, Any] = {
            "model_repo": self.model_repo,
            "text_encoder_repo": self.text_encoder_repo,
            "prompt": prompt,
            "pipeline": p_type,
            "height": h,
            "width": w,
            "num_frames": nf,
            "num_inference_steps": resolved_steps,
            "cfg_scale": float(cfg_scale),
            "seed": int(resolved_seed),
            "fps": int(fps),
            "output_path": str(out_p),
            "image": resolved_image,
            "end_image": resolved_end_image,
            "audio": bool(audio),
            "tiling": tiling,
            "lora_path": lora_path,
            "lora_strength": float(lora_strength),
            "spatial_upscaler": spatial_upscaler,
            "verbose": False,
        }
        if negative_prompt:
            gen_kwargs["negative_prompt"] = negative_prompt

        ltx_gen.generate_video(**gen_kwargs)

        try:
            self.last_peak_memory_gb = mx.get_peak_memory() / 1e9
        except Exception:
            self.last_peak_memory_gb = 0.0

        elapsed = time.perf_counter() - t0
        reclaim_metal_memory()
        logger.info(
            f"LTX-2 synthesis complete in {elapsed:.2f}s -> {out_p} "
            f"(peak={self.last_peak_memory_gb:.2f} GB)."
        )

        return {
            "output_path": str(out_p),
            "width": w,
            "height": h,
            "num_frames": nf,
            "fps": int(fps),
            "audio_enabled": bool(audio),
            "pipeline_mode": mode_clean,
            "steps": resolved_steps,
            "backend": self.backend,
            "generation_time_s": round(elapsed, 2),
            "peak_memory_gb": round(self.last_peak_memory_gb, 2),
        }
