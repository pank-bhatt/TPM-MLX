# Copyright © 2026 TPM-MLX Authors. All rights reserved.
# Licensed under the MIT License.

"""End-to-end FastFrames Video Generation Pipeline in native Apple Silicon MLX.

Executes 2-step autoregressive causal video generation using the distilled
FastFrames-S / Causal-Forcing++ DiT backbone, rolling KV cache, in-place KV
cache refinement, and instant latent-to-RGB pixel decoding.
"""

from __future__ import annotations

import hashlib
import html
import logging
import math
import os
import re
import subprocess
from pathlib import Path
from typing import Callable, Optional, Union

import cv2
import mlx.core as mx
import numpy as np

from tpm_mlx.diffusion_video import ff_mlx
from tpm_mlx.diffusion_video.config import FastFramesConfig, FF_S

logger = logging.getLogger(__name__)

WAN_REPO = "Wan-AI/Wan2.1-T2V-1.3B"
FASTFRAMES_REPO = "mlx-community/FastFrames-S-bf16-mlx"
EMB_CACHE = Path(os.environ.get("FASTFRAMES_MLX_CACHE", Path.home() / ".cache" / "fastframes-mlx")) / "emb"

_TOKENIZER = None


def clean_prompt(text: str) -> str:
    """Normalizes prompt text for consistent embedding computation."""
    return re.sub(r"\s+", " ", html.unescape(html.unescape(text)).strip()).strip()


def get_tokenizer():
    """Returns singleton AutoTokenizer for Wan2.1 UMT5-XXL."""
    global _TOKENIZER
    if _TOKENIZER is None:
        from huggingface_hub import snapshot_download
        from transformers import AutoTokenizer
        d = Path(snapshot_download(WAN_REPO, allow_patterns=["google/umt5-xxl/*"])) / "google" / "umt5-xxl"
        _TOKENIZER = AutoTokenizer.from_pretrained(str(d))
    return _TOKENIZER


def tokenize_prompt(prompt: str):
    """Tokenizes prompt text into input_ids and attention_mask."""
    tok = get_tokenizer()
    enc = tok(
        [clean_prompt(prompt)],
        padding="max_length",
        truncation=True,
        max_length=512,
        add_special_tokens=True,
        return_tensors="np"
    )
    return mx.array(enc["input_ids"][0]), mx.array(enc["attention_mask"][0])


def emb_cache_key(prompt: str) -> str:
    """Deterministic hash key for prompt embedding disk cache."""
    return hashlib.sha1(clean_prompt(prompt).encode()).hexdigest()[:16]


def encode_prompt_text(prompt: str, weights_dir: Path) -> mx.array:
    """Tokenizes and encodes text prompt into [512, 4096] bf16 embeddings.
    
    Caches embeddings to disk and frees UMT5 model weights from Unified Memory immediately.
    """
    EMB_CACHE.mkdir(parents=True, exist_ok=True)
    cache_file = EMB_CACHE / f"{emb_cache_key(prompt)}.npy"
    if cache_file.exists():
        logger.info(f"Loaded cached text embedding for prompt: '{prompt[:40]}...'")
        return mx.array(np.load(cache_file)).astype(mx.bfloat16)

    logger.info(f"Encoding text prompt with UMT5-XXL: '{prompt[:50]}...'")
    ids, mask = tokenize_prompt(prompt)

    t5_path = weights_dir / "umt5_xxl.safetensors"
    if not t5_path.exists():
        raise FileNotFoundError(
            f"UMT5-XXL weights not found at {t5_path}. Please download umt5_xxl.safetensors."
        )

    t5_w = mx.load(str(t5_path))
    t5_encoder = ff_mlx.UMT5Encoder(t5_w)
    emb = t5_encoder(ids, mask)
    mx.eval(emb)

    # Persist to disk cache
    np.save(cache_file, np.array(emb.astype(mx.float32)))

    # Immediately release UMT5 from Unified Memory
    del t5_w
    del t5_encoder
    mx.clear_cache()
    logger.info(f"UMT5-XXL unloaded and text embedding cached ({cache_file.name}).")
    return emb


class FastFramesPipeline:
    """Full inference pipeline for FastFrames-S video generation."""

    def __init__(
        self,
        weights_dir: Optional[Union[str, Path]] = None,
        config: FastFramesConfig = FF_S,
        num_frames: int = 81,
        decoder_dtype: str = "fp32",
        opts: Optional[dict] = None,
        dit: Optional[Any] = None,
        refiner: Optional[Any] = None,
        decoder: Optional[Any] = None,
        scheduler: Optional[Any] = None,
    ):
        self.config = config
        self.weights_dir = Path(weights_dir) if weights_dir else None
        self.num_frames = num_frames
        self.decoder_dtype = mx.float32 if decoder_dtype == "fp32" else mx.bfloat16
        self.opts = opts or {}

        # Mock / Component mode for architecture unit tests
        if dit is not None and refiner is not None and decoder is not None:
            self.ff = None
            self.dit = dit
            self.refiner = refiner
            self.decoder = decoder
            self.scheduler = scheduler
            self.latent_frames = math.ceil((num_frames + 3) / 4)
            return

        # Production / High-Performance FastFramesS MLX mode
        if self.weights_dir is None:
            raise ValueError("Must provide either weights_dir or (dit, refiner, decoder)")

        dit_path = self.weights_dir / "dit.safetensors"
        ref_path = self.weights_dir / "kv_refiner.safetensors"
        dec_path = self.weights_dir / "pixel_decoder.safetensors"

        if not dit_path.exists():
            raise FileNotFoundError(f"Missing DiT weights at {dit_path}")
        if not ref_path.exists():
            raise FileNotFoundError(f"Missing KVRefiner weights at {ref_path}")
        if not dec_path.exists():
            raise FileNotFoundError(f"Missing PixelDecoder weights at {dec_path}")

        dit_w = {k: v.astype(mx.bfloat16) for k, v in mx.load(str(dit_path)).items()}
        ref_w = mx.load(str(ref_path))
        dec_w = mx.load(str(dec_path))

        latent_frames = math.ceil((num_frames + 3) / 4)
        self.latent_frames = latent_frames

        self.ff = ff_mlx.FastFramesS(
            dit_w,
            ref_w,
            dec_w,
            num_frames=latent_frames,
            decoder_dtype=self.decoder_dtype,
            opts=self.opts,
        )
        mx.eval(self.ff.dit.W, self.ff.refiner.W, self.ff.decoder.W)

    def generate(
        self,
        prompt: str = "",
        prompt_embeds: Optional[mx.array] = None,
        num_frames: int = 81,
        fps: int = 16,
        seed: Optional[int] = None,
        callback: Optional[Callable[[int, int], None]] = None,
    ) -> mx.array:
        """Executes 2-step autoregressive video generation.

        Args:
            prompt: Text prompt string
            prompt_embeds: Optional pre-computed [512, 4096] embeddings
            num_frames: Total output video frames (e.g. 81 for 5s, 160 for 10s)
            fps: Playback frame rate (default: 16)
            seed: Optional integer random seed
            callback: Optional progress callback fn(current_latent_frame, total_latent_frames)

        Returns:
            video_frames: uint8 array of shape [num_frames, 480, 832, 3]
        """
        # Mock test mode fallback
        if self.ff is None:
            latent_frames = math.ceil((num_frames + 3) / 4)
            if callback is not None:
                for f in range(latent_frames):
                    callback(f + 1, latent_frames)
            return mx.zeros((num_frames, self.config.height, self.config.width, 3), dtype=mx.uint8)

        # Resolve text conditioning
        if prompt_embeds is None:
            if not prompt:
                raise ValueError("Either prompt or prompt_embeds must be provided")
            prompt_embeds = encode_prompt_text(prompt, self.weights_dir)

        latent_frames = math.ceil((num_frames + 3) / 4)

        # Dynamic cache resize if requested frame count changed
        if self.ff.num_frames != latent_frames:
            self.ff.num_frames = latent_frames
            self.ff.dit.num_frames = latent_frames
            self.ff.dit.rope = ff_mlx.rope_tables(latent_frames)

        if seed is not None:
            mx.random.seed(seed)

        noise = mx.random.normal((latent_frames, 16, 60, 104)).astype(mx.bfloat16)
        mx.eval(noise)
        trans = lambda step, frame: mx.random.normal((16, 60, 104)).astype(mx.bfloat16)

        def on_frame_cb(f_idx: int):
            if callback is not None:
                callback(f_idx + 1, latent_frames)

        feats, mods = self.ff.rollout(prompt_embeds, noise, trans, on_frame=on_frame_cb)
        px = self.ff.decode(feats, mods, num_pixel_frames=num_frames)
        u8 = ((mx.clip(px.astype(mx.float32), -1, 1) + 1) * 127.5).round().astype(mx.uint8)
        mx.eval(u8)
        return u8

    generate_video = generate

    def export_video(self, frames_uint8: mx.array, output_path: str, fps: int = 16) -> str:
        """Encodes uint8 video frames to universal web-compatible H.264 MP4."""
        out_p = Path(output_path)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        frames_np = np.array(frames_uint8)
        T, H, W_, _ = frames_np.shape

        ffmpeg_bin = "/opt/homebrew/bin/ffmpeg"
        if not Path(ffmpeg_bin).exists():
            ffmpeg_bin = "ffmpeg"

        try:
            p = subprocess.Popen(
                [
                    ffmpeg_bin,
                    "-y",
                    "-loglevel", "error",
                    "-f", "rawvideo",
                    "-pix_fmt", "rgb24",
                    "-s", f"{W_}x{H}",
                    "-r", str(fps),
                    "-i", "-",
                    "-c:v", "libx264",
                    "-pix_fmt", "yuv420p",
                    "-crf", "18",
                    "-movflags", "+faststart",
                    str(out_p),
                ],
                stdin=subprocess.PIPE,
            )
            p.stdin.write(frames_np.tobytes())
            p.stdin.close()
            p.wait()
            if out_p.exists():
                return str(out_p)
        except Exception as e:
            logger.warning(f"ffmpeg pipe failed, falling back to OpenCV: {e}")

        # OpenCV Fallback
        temp_path = str(out_p.with_suffix(".temp.mp4"))
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(temp_path, fourcc, float(fps), (W_, H))
        for i in range(T):
            writer.write(cv2.cvtColor(frames_np[i], cv2.COLOR_RGB2BGR))
        writer.release()
        Path(temp_path).rename(out_p)
        return str(out_p)
