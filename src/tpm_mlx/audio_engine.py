# Copyright © 2026 TPM-MLX Authors. All rights reserved.

"""
Native Apple Silicon Audio Engine (STT via Whisper & TTS via Chatterbox/Kokoro).
Uses mlx-audio directly in memory on the dedicated single-thread Metal GPU executor.
All audio decoding/encoding runs cleanly outside the MLX executor thread.
"""

from __future__ import annotations

import asyncio
import inspect
import io
import math
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, Generator, List, Optional, Tuple

import numpy as np

from tpm_mlx.utils import get_logger, reclaim_metal_memory

logger = get_logger("audio_engine")

MAX_AUDIO_UPLOAD_BYTES = 25 * 1024 * 1024
TARGET_SAMPLE_RATE = 16000


def _to_mono_float32_16k(pcm: np.ndarray, sample_rate: int) -> Tuple[np.ndarray, float]:
    """Converts arbitrary PCM array to mono float32 resampled to 16 kHz."""
    arr = np.asarray(pcm, dtype=np.float32)
    if arr.ndim > 1:
        arr = arr.mean(axis=1)
    if arr.size == 0:
        return np.zeros((0,), dtype=np.float32), 0.0

    duration = float(arr.size) / float(sample_rate) if sample_rate > 0 else 0.0
    if sample_rate != TARGET_SAMPLE_RATE and sample_rate > 0:
        from scipy.signal import resample_poly

        divisor = math.gcd(int(sample_rate), TARGET_SAMPLE_RATE)
        up = TARGET_SAMPLE_RATE // divisor
        down = int(sample_rate) // divisor
        arr = resample_poly(arr, up, down).astype(np.float32, copy=False)

    return np.ascontiguousarray(arr, dtype=np.float32), duration


def _read_wav_bytes(wav_bytes: bytes) -> Tuple[np.ndarray, int]:
    import soundfile as sf

    pcm, sr = sf.read(io.BytesIO(wav_bytes), dtype="float32", always_2d=False)
    return pcm, int(sr)


def _format_suffix(fmt_hint: Optional[str]) -> str:
    if not fmt_hint:
        return ".audio"
    cleaned = fmt_hint.strip().lower().lstrip(".")
    if not cleaned or not cleaned.isalnum():
        return ".audio"
    return f".{cleaned}"


def decode_audio_to_pcm16k_sync(
    raw_bytes: bytes,
    fmt_hint: Optional[str] = None,
) -> Tuple[np.ndarray, float]:
    """Synchronously decodes audio bytes to 16 kHz mono float32 PCM and duration."""
    if not raw_bytes:
        raise ValueError("Audio payload is empty.")

    # Fast path: soundfile (WAV, FLAC, OGG)
    try:
        pcm, sr = _read_wav_bytes(raw_bytes)
        return _to_mono_float32_16k(pcm, sr)
    except Exception:
        pass

    # Fallback path: ffmpeg (M4A, AAC, MP3, WebM, 3GP, Opus, etc.)
    suffix = _format_suffix(fmt_hint)
    with tempfile.TemporaryDirectory(prefix="tpm_audio_") as tmp_dir:
        in_path = Path(tmp_dir) / f"input{suffix}"
        in_path.write_bytes(raw_bytes)
        cmd = [
            "ffmpeg", "-y", "-loglevel", "error",
            "-i", str(in_path),
            "-ar", str(TARGET_SAMPLE_RATE),
            "-ac", "1",
            "-f", "wav",
            "pipe:1",
        ]
        res = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        if res.returncode != 0 or not res.stdout:
            err_msg = res.stderr.decode("utf-8", errors="replace").strip()
            raise ValueError(f"Failed to decode audio ({suffix}): {err_msg or 'ffmpeg produced no output'}")
        pcm, sr = _read_wav_bytes(res.stdout)
        return _to_mono_float32_16k(pcm, sr)


async def decode_audio_to_pcm16k(
    raw_bytes: bytes,
    fmt_hint: Optional[str] = None,
) -> Tuple[np.ndarray, float]:
    """Asynchronously decodes audio bytes to 16 kHz mono float32 PCM without blocking the event loop."""
    if not raw_bytes:
        raise ValueError("Audio payload is empty.")

    # Fast path: soundfile in thread
    try:
        pcm, sr = await asyncio.to_thread(_read_wav_bytes, raw_bytes)
        return _to_mono_float32_16k(pcm, sr)
    except Exception:
        pass

    # Fallback path: async ffmpeg subprocess
    suffix = _format_suffix(fmt_hint)
    with tempfile.TemporaryDirectory(prefix="tpm_audio_") as tmp_dir:
        in_path = Path(tmp_dir) / f"input{suffix}"
        in_path.write_bytes(raw_bytes)
        proc = await asyncio.create_subprocess_exec(
            "ffmpeg", "-y", "-loglevel", "error",
            "-i", str(in_path),
            "-ar", str(TARGET_SAMPLE_RATE),
            "-ac", "1",
            "-f", "wav",
            "pipe:1",
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        stdout, stderr = await proc.communicate()
        if proc.returncode != 0 or not stdout:
            err_msg = stderr.decode("utf-8", errors="replace").strip()
            raise ValueError(f"Failed to decode audio ({suffix}): {err_msg or 'ffmpeg produced no output'}")
        pcm, sr = _read_wav_bytes(stdout)
        return _to_mono_float32_16k(pcm, sr)


def pcm_to_int16_bytes(pcm: np.ndarray) -> bytes:
    """Converts float32 PCM array [-1, 1] to little-endian 16-bit PCM bytes."""
    arr = np.asarray(pcm, dtype=np.float32).reshape(-1)
    clipped = np.clip(arr, -1.0, 1.0)
    return (clipped * 32767.0).astype("<i2").tobytes()


def encode_audio_bytes(
    pcm: np.ndarray,
    sample_rate: int,
    response_format: str = "wav",
) -> Tuple[bytes, str]:
    """Encodes float32 mono PCM to the requested audio format and returns (bytes, mime_type)."""
    import soundfile as sf

    fmt = (response_format or "wav").strip().lower()
    arr = np.asarray(pcm, dtype=np.float32).reshape(-1)
    clipped = np.clip(arr, -1.0, 1.0)

    if fmt == "pcm":
        return pcm_to_int16_bytes(clipped), "audio/pcm"

    if fmt == "wav":
        buf = io.BytesIO()
        sf.write(buf, clipped, int(sample_rate), format="WAV", subtype="PCM_16")
        return buf.getvalue(), "audio/wav"

    if fmt == "flac":
        buf = io.BytesIO()
        sf.write(buf, clipped, int(sample_rate), format="FLAC")
        return buf.getvalue(), "audio/flac"

    if fmt in ("mp3", "opus"):
        wav_buf = io.BytesIO()
        sf.write(wav_buf, clipped, int(sample_rate), format="WAV", subtype="PCM_16")
        wav_bytes = wav_buf.getvalue()

        if fmt == "mp3":
            cmd = [
                "ffmpeg", "-y", "-loglevel", "error",
                "-f", "wav", "-i", "pipe:0",
                "-f", "mp3", "pipe:1",
            ]
            mime = "audio/mpeg"
        else:
            cmd = [
                "ffmpeg", "-y", "-loglevel", "error",
                "-f", "wav", "-i", "pipe:0",
                "-c:a", "libopus", "-f", "ogg", "pipe:1",
            ]
            mime = "audio/ogg"

        res = subprocess.run(cmd, input=wav_bytes, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        if res.returncode != 0 or not res.stdout:
            err_msg = res.stderr.decode("utf-8", errors="replace").strip()
            raise RuntimeError(f"ffmpeg failed to encode {fmt}: {err_msg}")
        return res.stdout, mime

    raise ValueError(f"Unsupported response_format '{response_format}'. Supported: wav, mp3, pcm, flac, opus.")


def _filter_supported_kwargs(fn: Any, kwargs: Dict[str, Any]) -> Dict[str, Any]:
    """Filters kwargs to those accepted by fn (unless fn accepts **kwargs)."""
    try:
        sig = inspect.signature(fn)
    except (TypeError, ValueError):
        return kwargs
    params = sig.parameters
    if any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()):
        return kwargs
    return {k: v for k, v in kwargs.items() if k in params}


def _normalize_segments(raw_segments: Any) -> List[Dict[str, Any]]:
    """Normalizes STTOutput segments into a list of dicts matching TranscriptionSegment."""
    if not raw_segments:
        return []
    out: List[Dict[str, Any]] = []
    for idx, seg in enumerate(raw_segments):
        if isinstance(seg, dict):
            out.append({
                "id": int(seg.get("id", idx)),
                "start": float(seg.get("start", 0.0)),
                "end": float(seg.get("end", 0.0)),
                "text": str(seg.get("text", "")).strip(),
            })
        else:
            out.append({
                "id": int(getattr(seg, "id", idx)),
                "start": float(getattr(seg, "start", 0.0)),
                "end": float(getattr(seg, "end", 0.0)),
                "text": str(getattr(seg, "text", "")).strip(),
            })
    return out


class MLXSTTEngine:
    """In-memory Speech-to-Text engine wrapping mlx_audio.stt (Whisper)."""

    def __init__(self, model_id: str = "mlx-community/whisper-large-v3-turbo"):
        self.model_id = model_id
        self.model: Optional[Any] = None

    @property
    def is_loaded(self) -> bool:
        return self.model is not None

    def load_pipeline(self, model_id: Optional[str] = None) -> None:
        target = model_id or self.model_id
        if self.model is not None and self.model_id == target:
            return
        self.unload()
        import mlx_audio.stt as stt_mod

        t0 = time.perf_counter()
        logger.info(f"Loading STT model '{target}' on MLX...")
        self.model = stt_mod.load(target)
        self.model_id = target
        # Legacy mlx-community/whisper-* repos omit preprocessor_config.json & tokenizer files.
        # Attach the matching OpenAI WhisperProcessor fallback when mlx_audio leaves _processor=None.
        if hasattr(self.model, "_processor") and getattr(self.model, "_processor", None) is None:
            self._attach_fallback_whisper_processor(target)
        logger.info(f"STT model '{target}' loaded in {time.perf_counter() - t0:.2f}s.")

    def _attach_fallback_whisper_processor(self, model_id: str) -> None:
        from transformers import WhisperProcessor

        lower = model_id.lower()
        if "large-v3-turbo" in lower or "turbo" in lower:
            fallback = "openai/whisper-large-v3-turbo"
        elif "large-v3" in lower:
            fallback = "openai/whisper-large-v3"
        elif "large-v2" in lower:
            fallback = "openai/whisper-large-v2"
        elif "medium.en" in lower:
            fallback = "openai/whisper-medium.en"
        elif "medium" in lower:
            fallback = "openai/whisper-medium"
        elif "small.en" in lower:
            fallback = "openai/whisper-small.en"
        elif "small" in lower:
            fallback = "openai/whisper-small"
        elif "base.en" in lower:
            fallback = "openai/whisper-base.en"
        elif "base" in lower:
            fallback = "openai/whisper-base"
        elif "tiny.en" in lower:
            fallback = "openai/whisper-tiny.en"
        elif "tiny" in lower:
            fallback = "openai/whisper-tiny"
        else:
            fallback = "openai/whisper-large-v3-turbo"

        logger.info(f"Attaching fallback WhisperProcessor from '{fallback}' for legacy repo '{model_id}'...")
        self.model._processor = WhisperProcessor.from_pretrained(fallback)

    def transcribe(
        self,
        audio_pcm: np.ndarray,
        language: Optional[str] = None,
        prompt: Optional[str] = None,
        task: str = "transcribe",
        temperature: float = 0.0,
        word_timestamps: bool = False,
    ) -> Dict[str, Any]:
        if self.model is None:
            self.load_pipeline(self.model_id)

        t0 = time.perf_counter()
        kwargs: Dict[str, Any] = {
            "language": language or None,
            "task": task,
            "temperature": temperature,
            "initial_prompt": prompt or None,
            "return_timestamps": True,
            "word_timestamps": word_timestamps,
        }
        filtered = _filter_supported_kwargs(self.model.generate, kwargs)
        result = self.model.generate(audio_pcm, **filtered)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        if isinstance(result, dict):
            text = str(result.get("text", "")).strip()
            lang = result.get("language", language)
            segments = _normalize_segments(result.get("segments"))
        else:
            text = str(getattr(result, "text", "")).strip()
            lang = getattr(result, "language", None) or language
            segments = _normalize_segments(getattr(result, "segments", None))

        return {
            "text": text,
            "language": lang,
            "segments": segments,
            "inference_ms": round(elapsed_ms, 2),
        }

    def unload(self) -> None:
        if self.model is not None:
            old = self.model
            self.model = None
            del old
            reclaim_metal_memory()
            logger.info(f"STT engine '{self.model_id}' unloaded and Metal cache reclaimed.")


class MLXTTSEngine:
    """In-memory Text-to-Speech engine wrapping mlx_audio.tts (Chatterbox / Kokoro)."""

    def __init__(self, model_id: str = "mlx-community/chatterbox-multilingual-v3"):
        self.model_id = model_id
        self.model: Optional[Any] = None
        self.sample_rate: int = 24000

    @property
    def is_loaded(self) -> bool:
        return self.model is not None

    def load_pipeline(self, model_id: Optional[str] = None) -> None:
        target = model_id or self.model_id
        if self.model is not None and self.model_id == target:
            return
        self.unload()
        import mlx_audio.tts as tts_mod

        t0 = time.perf_counter()
        logger.info(f"Loading TTS model '{target}' on MLX...")
        self.model = tts_mod.load(target)
        self.model_id = target
        self.sample_rate = int(getattr(self.model, "sample_rate", 24000))
        logger.info(f"TTS model '{target}' loaded in {time.perf_counter() - t0:.2f}s (sr={self.sample_rate}).")

    def _build_gen_kwargs(
        self,
        text: str,
        voice: Optional[str] = "default",
        speed: float = 1.0,
        lang_code: str = "en",
        ref_audio: Optional[Any] = None,
        exaggeration: float = 0.1,
        stream: bool = False,
    ) -> Dict[str, Any]:
        resolved_voice = None if (voice is None or voice == "default") else voice
        raw_kwargs: Dict[str, Any] = {
            "text": text,
            "voice": resolved_voice,
            "speed": speed,
            "lang_code": lang_code,
            "exaggeration": exaggeration,
            "verbose": False,
            "stream": stream,
        }
        if ref_audio is not None:
            if isinstance(ref_audio, np.ndarray):
                import mlx.core as mx
                mx_ref = mx.array(ref_audio)
                raw_kwargs["audio_prompt"] = mx_ref
                raw_kwargs["audio_prompt_sr"] = TARGET_SAMPLE_RATE
                raw_kwargs["ref_audio"] = mx_ref
            else:
                raw_kwargs["ref_audio"] = ref_audio
        filtered = _filter_supported_kwargs(self.model.generate, raw_kwargs)
        # Prefer explicit audio_prompt + audio_prompt_sr when accepted so sample rate is never misassumed
        if "audio_prompt" in filtered and "audio_prompt_sr" in filtered:
            filtered.pop("ref_audio", None)
        return filtered

    @staticmethod
    def _chunk_to_numpy(audio_obj: Any) -> np.ndarray:
        arr = np.asarray(audio_obj, dtype=np.float32)
        if arr.ndim > 1:
            arr = arr.reshape(-1)
        return arr

    def synthesize(
        self,
        text: str,
        voice: Optional[str] = "default",
        speed: float = 1.0,
        lang_code: str = "en",
        ref_audio: Optional[Any] = None,
        exaggeration: float = 0.1,
    ) -> Tuple[np.ndarray, int, float]:
        if self.model is None:
            self.load_pipeline(self.model_id)

        t0 = time.perf_counter()
        kwargs = self._build_gen_kwargs(
            text=text,
            voice=voice,
            speed=speed,
            lang_code=lang_code,
            ref_audio=ref_audio,
            exaggeration=exaggeration,
            stream=False,
        )
        chunks: List[np.ndarray] = []
        sr = self.sample_rate
        for res in self.model.generate(**kwargs):
            chunk_audio = getattr(res, "audio", None)
            if chunk_audio is None:
                continue
            chunk_sr = getattr(res, "sample_rate", None)
            if chunk_sr:
                sr = int(chunk_sr)
            chunks.append(self._chunk_to_numpy(chunk_audio))

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        if not chunks:
            return np.zeros((0,), dtype=np.float32), sr, round(elapsed_ms, 2)
        full_pcm = np.concatenate(chunks, axis=0)
        return full_pcm, sr, round(elapsed_ms, 2)

    def synthesize_stream(
        self,
        text: str,
        voice: Optional[str] = "default",
        speed: float = 1.0,
        lang_code: str = "en",
        ref_audio: Optional[Any] = None,
        exaggeration: float = 0.1,
    ) -> Generator[Tuple[np.ndarray, int], None, None]:
        if self.model is None:
            self.load_pipeline(self.model_id)

        kwargs = self._build_gen_kwargs(
            text=text,
            voice=voice,
            speed=speed,
            lang_code=lang_code,
            ref_audio=ref_audio,
            exaggeration=exaggeration,
            stream=True,
        )
        sr = self.sample_rate
        for res in self.model.generate(**kwargs):
            chunk_audio = getattr(res, "audio", None)
            if chunk_audio is None:
                continue
            chunk_sr = getattr(res, "sample_rate", None)
            if chunk_sr:
                sr = int(chunk_sr)
            yield self._chunk_to_numpy(chunk_audio), sr

    def unload(self) -> None:
        if self.model is not None:
            old = self.model
            self.model = None
            del old
            reclaim_metal_memory()
            logger.info(f"TTS engine '{self.model_id}' unloaded and Metal cache reclaimed.")


class MLXSFXEngine:
    """Native Apple Silicon SFX & ambient audio generator via mlx-audio music (Stable Audio 3)."""

    DEFAULT_MODEL = "mlx-community/stable-audio-3-small-sfx"

    def __init__(self, model_id: str = DEFAULT_MODEL):
        self.model_id = model_id
        self.model: Any = None
        self.sample_rate: int = 44100

    @property
    def is_loaded(self) -> bool:
        return self.model is not None

    def load_pipeline(self, model_id: Optional[str] = None) -> None:
        from mlx_audio.music import load as load_music_model

        target = model_id or self.model_id
        if self.model is not None and self.model_id == target:
            return
        self.unload()
        t0 = time.perf_counter()
        logger.info(f"Loading MLX SFX model '{target}'...")
        self.model = load_music_model(target)
        self.model_id = target
        sr = getattr(self.model, "sample_rate", None)
        if sr:
            self.sample_rate = int(sr)
        logger.info(f"Loaded MLX SFX model '{target}' in {time.perf_counter() - t0:.2f}s (sr={self.sample_rate}Hz).")

    def generate(
        self,
        prompt: str,
        duration: float = 4.0,
        steps: int = 8,
        seed: Optional[int] = None,
        cfg_scale: float = 1.0,
    ) -> Tuple[np.ndarray, int, float]:
        if self.model is None:
            self.load_pipeline(self.model_id)
        if not prompt or not prompt.strip():
            raise ValueError("SFX prompt cannot be empty.")

        t0 = time.perf_counter()
        eff_seed = int(seed) if seed is not None else 0
        sr = self.sample_rate
        chunks: List[np.ndarray] = []
        for res in self.model.generate(
            text=prompt.strip(),
            duration=float(duration),
            steps=int(steps),
            seed=eff_seed,
            cfg_scale=float(cfg_scale),
        ):
            chunk = getattr(res, "audio", None)
            if chunk is None:
                continue
            chunk_sr = getattr(res, "sample_rate", None)
            if chunk_sr:
                sr = int(chunk_sr)
            arr = np.asarray(chunk, dtype=np.float32)
            chunks.append(arr)

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        if not chunks:
            return np.zeros((0,), dtype=np.float32), sr, round(elapsed_ms, 2)
        full_pcm = np.concatenate(chunks, axis=0)
        return full_pcm, sr, round(elapsed_ms, 2)

    def unload(self) -> None:
        if self.model is not None:
            old = self.model
            self.model = None
            del old
            reclaim_metal_memory()
            logger.info(f"SFX engine '{self.model_id}' unloaded and Metal cache reclaimed.")
