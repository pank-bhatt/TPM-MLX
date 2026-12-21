# Copyright © 2026 TPM-MLX Authors. All rights reserved.
# Licensed under the MIT License.

"""Wan 2.1 4-bit Diffusion Transformer (DiT) & VAE integration in native MLX.

Encapsulates 4-bit quantized Wan 2.1 DiT (group-size 64), temporal streaming VAE,
and FlowUniPC scheduler for text-to-video and image-to-video generation on Apple Silicon.
"""

from __future__ import annotations

import logging
import os
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple, Union

import mlx.core as mx
import mlx.nn as nn
import numpy as np
from PIL import Image

from mlx_video.models.wan_2.config import WanModelConfig
from mlx_video.models.wan_2.scheduler import FlowUniPCScheduler
from mlx_video.models.wan_2.vae import WanVAE
from mlx_video.models.wan_2.wan_2 import WanModel

from tpm_mlx.utils import reclaim_metal_memory, get_active_memory_gb

logger = logging.getLogger(__name__)

PHANTOM_REPO = "mlx-community/Phantom-Wan-1.3B"
WAN_T2V_REPO = "Wan-AI/Wan2.1-T2V-1.3B"

QUANT_SKIP = ("patch_embedding_proj", "text_embedding", "time_embedding", "time_projection", "head")

NEG_PROMPT_DEFAULT = (
    "色调艳丽，过曝，静态，细节模糊不清，字幕，风格，作品，画作，画面，静止，整体发灰，最差质量，"
    "低质量，JPEG压缩残留，丑陋的，残缺的，多余的手指，画得不好的手部，画得不好的脸部，畸形的，"
    "毁容的，形态畸形的肢体，手指融合，静止不动的画面，杂乱的背景，三条腿，背景人很多，倒着走"
)


def quant_predicate(path: str, module: Any) -> bool:
    """Predicate for 4-bit quantization skipping precision-sensitive projections."""
    return isinstance(module, nn.Linear) and not any(s in path for s in QUANT_SKIP)


def resolve_phantom_weights() -> Dict[str, Path]:
    """Resolves or downloads Phantom-Wan 4-bit safetensors."""
    cache_dir = Path.home() / ".cache/huggingface/hub/models--mlx-community--Phantom-Wan-1.3B/snapshots"
    if cache_dir.exists():
        for snap in cache_dir.glob("*"):
            t4 = snap / "transformer-4bit.safetensors"
            vd = snap / "vae-decoder.safetensors"
            ve = snap / "vae-encoder.safetensors"
            if t4.exists() and vd.exists() and ve.exists():
                return {"transformer": t4, "vae_decoder": vd, "vae_encoder": ve, "snapshot": snap}

    from huggingface_hub import hf_hub_download
    logger.info(f"Downloading Phantom-Wan 4-bit weights from {PHANTOM_REPO}...")
    t4 = Path(hf_hub_download(PHANTOM_REPO, "transformer-4bit.safetensors"))
    vd = Path(hf_hub_download(PHANTOM_REPO, "vae-decoder.safetensors"))
    ve = Path(hf_hub_download(PHANTOM_REPO, "vae-encoder.safetensors"))
    return {"transformer": t4, "vae_decoder": vd, "vae_encoder": ve, "snapshot": t4.parent}


class Wan21Pipeline:
    """Unified 4-bit Wan2.1 T2V & Phantom-Wan S2V Inference Pipeline."""

    def __init__(
        self,
        weights_dir: Optional[Union[str, Path]] = None,
        model_type: str = "phantom",  # "phantom" or "t2v"
        device_dtype: mx.Dtype = mx.bfloat16,
    ):
        self.model_type = model_type
        self.device_dtype = device_dtype
        self.weights = resolve_phantom_weights()
        self.cfg = WanModelConfig.wan21_t2v_1_3b()

    def load_model(self) -> WanModel:
        """Loads and quantizes WanModel to 4-bit."""
        logger.info(f"Instantiating WanModel-1.3B (4-bit)...")
        model = WanModel(self.cfg)
        nn.quantize(model, group_size=64, bits=4, class_predicate=quant_predicate)
        weights_path = self.weights["transformer"]
        weights = mx.load(str(weights_path))
        model.load_weights(list(weights.items()), strict=False)
        mx.eval(model.parameters())
        logger.info(f"WanModel 4-bit loaded ({get_active_memory_gb():.2f} GB RAM).")
        return model

    def load_vae_encoder(self) -> WanVAE:
        """Loads WanVAE encoder for reference images."""
        enc = WanVAE(z_dim=16, encoder=True)
        enc_weights = mx.load(str(self.weights["vae_encoder"]))
        enc.load_weights(list(enc_weights.items()), strict=False)
        mx.eval(enc.parameters())
        return enc

    def load_vae_decoder(self) -> WanVAE:
        """Loads WanVAE decoder for video synthesis."""
        dec = WanVAE(z_dim=16, encoder=False)
        dec_weights = mx.load(str(self.weights["vae_decoder"]))
        dec.load_weights(list(dec_weights.items()), strict=False)
        mx.eval(dec.parameters())
        return dec

    def generate_s2v(
        self,
        prompt: str,
        ref_images: List[Union[str, Path, Image.Image]],
        num_frames: int = 81,
        width: int = 832,
        height: int = 480,
        steps: int = 25,
        shift: float = 5.0,
        guide_img: float = 5.0,
        guide_text: float = 7.5,
        seed: Optional[int] = None,
        callback: Optional[Callable[[int, int], None]] = None,
    ) -> np.ndarray:
        """Executes Phantom-Wan Subject-to-Video generation conditioned on reference image(s)."""
        from phantom_wan_mlx.model.reference import encode_references
        from tpm_mlx.diffusion_video.pipeline import encode_prompt_text

        t_start = time.perf_counter()
        f_latent = (num_frames - 1) // self.cfg.vae_stride[0] + 1
        h_latent = height // self.cfg.vae_stride[1]
        w_latent = width // self.cfg.vae_stride[2]

        # Stage 1: Text Conditioning (purged immediately)
        # Find FastFrames or Wan snapshot for umt5_xxl
        from tpm_mlx.engine_video import MLXVideoEngine, FASTFRAMES_REPO
        dummy_eng = MLXVideoEngine()
        ff_weights_dir = dummy_eng._resolve_weights("apple/FastFrames-S")
        ctx = encode_prompt_text(prompt, ff_weights_dir)
        ctx_null = encode_prompt_text(NEG_PROMPT_DEFAULT, ff_weights_dir)

        # Stage 2: Encode Reference Images
        logger.info(f"Encoding {len(ref_images)} reference image(s)...")
        enc = self.load_vae_encoder()
        pil_refs = []
        for r in ref_images:
            if isinstance(r, (str, Path)):
                pil_refs.append(Image.open(str(r)).convert("RGB"))
            elif isinstance(r, Image.Image):
                pil_refs.append(r.convert("RGB"))
        ref_latents = encode_references(enc, pil_refs, width, height)
        del enc
        reclaim_metal_memory()

        # Stage 3: Diffusion Latent Sampling
        logger.info(f"Denoising {f_latent} latent frames ({num_frames} video frames, {steps} steps)...")
        model = self.load_model()
        from phantom_wan_mlx.model import dit as DIT
        from mlx_video.models.wan_2.scheduler import FlowUniPCScheduler

        refs = ref_latents[0]
        k = refs.shape[1]
        refs_neg = mx.zeros_like(refs)
        patch = self.cfg.patch_size

        rope, seq_len = DIT.prepare_grid(model, f_latent + k, h_latent, w_latent, patch)
        sched = FlowUniPCScheduler(num_train_timesteps=getattr(self.cfg, "num_train_timesteps", 1000))
        sched.set_timesteps(steps, shift=shift)

        if seed is not None:
            mx.random.seed(seed)
        latent = mx.random.normal((16, f_latent + k, h_latent, w_latent))

        for i, t in enumerate(sched.timesteps):
            t_arr = mx.array([t])
            noisy_target = latent[:, :-k]
            inp_refs = mx.concatenate([noisy_target, refs], axis=1)
            inp_zero = mx.concatenate([noisy_target, refs_neg], axis=1)

            pos_it = DIT.forward(model, inp_refs, t_arr, ctx, rope, seq_len)[0]
            pos_i = DIT.forward(model, inp_refs, t_arr, ctx_null, rope, seq_len)[0]
            neg = DIT.forward(model, inp_zero, t_arr, ctx_null, rope, seq_len)[0]

            noise_pred = neg + guide_img * (pos_i - neg) + guide_text * (pos_it - pos_i)
            latent = sched.step(noise_pred[None], t, latent[None]).squeeze(0)
            mx.eval(latent)
            mx.clear_cache()
            if callback:
                callback(i + 1, steps)

        x0 = latent[:, :-k]
        del model
        reclaim_metal_memory()

        # Stage 4: Tiled VAE Decode
        logger.info(f"Tiled VAE decoding {f_latent} latent frames...")
        dec = self.load_vae_decoder()
        video = dec.decode_tiled(x0[None])
        mx.eval(video)
        del dec
        reclaim_metal_memory()

        # Convert [1, 3, T, H, W] in [-1, 1] -> [T, H, W, 3] uint8
        video_np = np.array(video[0]).transpose(1, 2, 3, 0)
        frames_uint8 = ((video_np + 1.0) / 2.0 * 255.0).clip(0, 255).astype(np.uint8)
        logger.info(f"Synthesized {len(frames_uint8)} frames in {time.perf_counter() - t_start:.2f}s.")
        return frames_uint8

    def generate_t2v(
        self,
        prompt: str,
        num_frames: int = 81,
        width: int = 832,
        height: int = 480,
        steps: int = 25,
        shift: float = 5.0,
        guide_text: float = 7.5,
        seed: Optional[int] = None,
        callback: Optional[Callable[[int, int], None]] = None,
    ) -> np.ndarray:
        """Executes pure text-to-video generation with standard Classifier-Free Guidance."""
        from tpm_mlx.diffusion_video.pipeline import encode_prompt_text
        from phantom_wan_mlx.model import dit as DIT

        t_start = time.perf_counter()
        f_latent = (num_frames - 1) // self.cfg.vae_stride[0] + 1
        h_latent = height // self.cfg.vae_stride[1]
        w_latent = width // self.cfg.vae_stride[2]

        from tpm_mlx.engine_video import MLXVideoEngine
        dummy_eng = MLXVideoEngine()
        ff_weights_dir = dummy_eng._resolve_weights("apple/FastFrames-S")
        ctx = encode_prompt_text(prompt, ff_weights_dir)
        ctx_null = encode_prompt_text(NEG_PROMPT_DEFAULT, ff_weights_dir)

        model = self.load_model()
        rope, seq_len = DIT.prepare_grid(model, f_latent, h_latent, w_latent, self.cfg.patch_size)
        sched = FlowUniPCScheduler(num_train_timesteps=getattr(self.cfg, "num_train_timesteps", 1000))
        sched.set_timesteps(steps, shift=shift)

        if seed is not None:
            mx.random.seed(seed)
        latent = mx.random.normal((16, f_latent, h_latent, w_latent))

        for i, t in enumerate(sched.timesteps):
            t_arr = mx.array([t])
            pos = DIT.forward(model, latent, t_arr, ctx, rope, seq_len)[0]
            neg = DIT.forward(model, latent, t_arr, ctx_null, rope, seq_len)[0]
            noise_pred = neg + guide_text * (pos - neg)
            latent = sched.step(noise_pred[None], t, latent[None]).squeeze(0)
            mx.eval(latent)
            mx.clear_cache()
            if callback:
                callback(i + 1, steps)

        del model
        reclaim_metal_memory()

        logger.info(f"Tiled VAE decoding {f_latent} latent frames...")
        dec = self.load_vae_decoder()
        video = dec.decode_tiled(latent[None])
        mx.eval(video)
        del dec
        reclaim_metal_memory()

        video_np = np.array(video[0]).transpose(1, 2, 3, 0)
        frames_uint8 = ((video_np + 1.0) / 2.0 * 255.0).clip(0, 255).astype(np.uint8)
        logger.info(f"Synthesized {len(frames_uint8)} T2V frames in {time.perf_counter() - t_start:.2f}s.")
        return frames_uint8
