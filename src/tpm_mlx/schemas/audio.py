# Copyright © 2026 TPM-MLX Authors. All rights reserved.

"""Pydantic schemas for OpenAI-compatible Audio (STT / TTS) endpoints."""

from typing import List, Optional
from pydantic import BaseModel, Field


class TranscriptionSegment(BaseModel):
    """Individual timestamped transcription segment."""

    id: int
    start: float
    end: float
    text: str


class TranscriptionResponse(BaseModel):
    """Response payload for POST /v1/audio/transcriptions and /v1/audio/translations."""

    text: str
    task: Optional[str] = None
    language: Optional[str] = None
    duration: Optional[float] = None
    segments: Optional[List[TranscriptionSegment]] = None
    inference_ms: Optional[float] = None


class SpeechRequest(BaseModel):
    """Request payload for POST /v1/audio/speech."""

    model: str = Field(
        default="mlx-community/chatterbox-multilingual-v3",
        description="Target TTS model identifier",
    )
    input: str = Field(
        ...,
        min_length=1,
        description="Text to synthesize into spoken audio",
    )
    voice: Optional[str] = Field(
        default="default",
        description="Voice preset identifier (or 'default')",
    )
    response_format: str = Field(
        default="mp3",
        description="Audio output format: 'wav', 'mp3', 'pcm', 'flac', or 'opus'",
    )
    speed: float = Field(
        default=1.0,
        ge=0.25,
        le=4.0,
        description="Playback speed multiplier (0.25 to 4.0)",
    )
    lang_code: str = Field(
        default="en",
        description="ISO language code (e.g. 'en', 'hi')",
    )
    ref_audio: Optional[str] = Field(
        default=None,
        description="Optional reference audio (base64, data URI, or filename inside static/audio) for voice cloning",
    )
    exaggeration: float = Field(
        default=0.1,
        ge=0.0,
        le=2.0,
        description="Expressiveness exaggeration parameter for Chatterbox TTS",
    )


class LoadAudioModelRequest(BaseModel):
    """Request payload for POST /v1/audio/models/load."""

    model_id: str = Field(..., description="Hugging Face repo ID or local path")
    modality: str = Field(default="stt", description="Audio modality: 'stt' or 'tts'")


class UnloadAudioModelRequest(BaseModel):
    """Request payload for POST /v1/audio/models/unload."""

    modality: str = Field(default="all", description="Audio modality to unload: 'stt', 'tts', or 'all'")


class SfxRequest(BaseModel):
    """Request payload for POST /v1/audio/sfx (Stable Audio 3 Small SFX via mlx-audio)."""

    model: str = Field(
        default="mlx-community/stable-audio-3-small-sfx",
        description="Target SFX/ambience model identifier",
    )
    prompt: str = Field(..., min_length=1, description="Text description of the sound effect or ambience")
    duration: float = Field(default=4.0, ge=0.5, le=30.0, description="Duration in seconds (0.5 to 30.0)")
    steps: int = Field(default=8, ge=1, le=50, description="Diffusion steps (default: 8)")
    seed: Optional[int] = Field(default=None, description="Optional deterministic seed")
    cfg_scale: float = Field(default=1.0, ge=0.5, le=15.0, description="Classifier-free guidance scale")
    response_format: str = Field(
        default="wav",
        description="Audio output format: 'wav', 'mp3', 'flac', or 'opus'",
    )
