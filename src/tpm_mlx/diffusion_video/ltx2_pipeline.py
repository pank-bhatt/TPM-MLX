# Copyright © 2026 TPM-MLX Authors. All rights reserved.

"""Native Apple Silicon LTX-2 Fast Video + Synchronized Audio Pipeline.

Wraps `mlx_video.models.ltx_2.generate.generate_video` to provide:
  - Fast distilled 8-step synthesis or high-quality dev synthesis
  - Native synchronized audio generation & muxing
  - Image-to-Video (I2V) and First-Last-Frame (FLF2V) conditioning
  - Optional two-stage latent spatial upsampling
  - Optional LoRA merging
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any, Dict, Optional, Tuple, Union

import mlx.core as mx

from tpm_mlx.utils import get_logger, reclaim_metal_memory

logger = get_logger("diffusion_video.ltx2_pipeline")

DEFAULT_LTX2_REPO = "Lightricks/LTX-2"


def align_ltx2_dimensions(width: int, height: int, num_frames: int) -> Tuple[int, int, int]:
    """Aligns width/height to multiples of 32 and num_frames to 8*k + 1 for LTX-2."""
    w = max(32, (int(width) // 32) * 32)
    h = max(32, (int(height) // 32) * 32)
    nf = max(0, (int(num_frames) - 1 + 4) // 8) * 8 + 1
    return w, h, nf


class LTX2Pipeline:
    """Sovereign LTX-2 wrapper over mlx_video.models.ltx_2 with strict memory telemetry."""

    def __init__(
        self,
        model_repo: str = DEFAULT_LTX2_REPO,
        text_encoder_repo: Optional[str] = None,
    ):
        self.model_repo = model_repo
        self.text_encoder_repo = text_encoder_repo
        self.last_peak_memory_gb: float = 0.0
        logger.info(f"Initialized LTX-2 pipeline wrapper (repo='{self.model_repo}').")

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
        audio: bool = True,
        pipeline_mode: str = "distilled",
        lora_path: Optional[str] = None,
        lora_strength: float = 1.0,
        spatial_upscaler: Optional[str] = None,
        tiling: str = "auto",
    ) -> Dict[str, Any]:
        """Executes LTX-2 video (+ optional synchronized audio) generation."""
        from mlx_video.models.ltx_2 import generate as ltx_gen

        w, h, nf = align_ltx2_dimensions(width, height, num_frames)
        mode_clean = (pipeline_mode or "distilled").strip().lower()
        if mode_clean == "dev":
            p_type = ltx_gen.PipelineType.DEV
            resolved_steps = steps if steps is not None else 30
        else:
            p_type = ltx_gen.PipelineType.DISTILLED
            resolved_steps = steps if steps is not None else 8

        out_p = Path(output_path)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        resolved_seed = seed if (seed is not None and seed >= 0) else 42

        try:
            mx.reset_peak_memory()
        except Exception:
            pass
        self.last_peak_memory_gb = 0.0

        t0 = time.perf_counter()
        logger.info(
            f"Starting LTX-2 synthesis: {w}x{h}, {nf} frames @ {fps}fps, "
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
            "image": image,
            "end_image": end_image,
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
            "generation_time_s": round(elapsed, 2),
            "peak_memory_gb": round(self.last_peak_memory_gb, 2),
        }
