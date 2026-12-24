"""Pydantic schemas for Video Generation and AI Video Director endpoints."""

import os
from typing import Any, Dict, List, Literal, Optional
from pydantic import BaseModel, Field


class VideoGenerationRequest(BaseModel):
    """Request payload for POST /v1/video/generations."""

    model: Optional[str] = Field(
        default="PocketAiHub/Wan2.2-T2V-A14B-MLX",
        description="Target video model identifier ('dgrauet/ltx-2.5-mlx-q4', 'PocketAiHub/Wan2.2-T2V-A14B-MLX', 'Lightricks/LTX-2', 'apple/FastFrames-S')",
    )
    prompt: str = Field(
        ...,
        description="Text description of the video to generate",
    )
    negative_prompt: Optional[str] = Field(
        default=None,
        description="Optional negative prompt text for classifier-free guidance",
    )
    guidance_scale: Optional[float] = Field(
        default=None,
        ge=1.0,
        le=20.0,
        description="Guidance scale for classifier-free guidance (e.g. 3.0 to 5.0)",
    )
    image_url: Optional[str] = Field(
        default=None,
        description="Optional anchor reference image path or URL for Image-to-Video synthesis",
    )
    end_image_url: Optional[str] = Field(
        default=None,
        description="Optional ending keyframe path or URL for First-Last-Frame (FLF2V) conditioning",
    )
    reference_images: Optional[List[str]] = Field(
        default=None,
        description="Optional list of character/subject reference images for multi-subject S2V",
    )
    num_frames: int = Field(
        default=81,
        ge=5,
        le=481,
        description="Total output video frames (81 = ~5s @ 16fps; 73 = 3s, 121 = 5s, 241 = 10s @ 24fps for LTX-2.5)",
    )
    fps: int = Field(
        default=16,
        ge=8,
        le=30,
        description="Playback frames per second (default: 16)",
    )
    height: int = Field(
        default=480,
        description="Output video height (default: 480)",
    )
    width: int = Field(
        default=832,
        description="Output video width (default: 832)",
    )
    resolution: Optional[str] = Field(
        default=None,
        description="Optional resolution preset: 'preview' (640x368), '480p' (832x480), '720p' (1280x720), '1080p' (1920x1024), 'portrait' (480x832), 'square' (512x512)",
    )
    steps: Optional[int] = Field(
        default=None,
        ge=1,
        le=100,
        description="Diffusion sampling steps (default: 10 for Wan2.2, 25 for Wan2.1/Phantom, 2 for FastFrames)",
    )
    seed: Optional[int] = Field(
        default=None,
        description="Deterministic random seed for generation",
    )
    profile: Optional[str] = Field(
        default="performance",
        description="Execution profile: 'performance' (~12-16 GB RAM, ~35% faster batched B=2 CFG) or 'balanced' (<9 GB ceiling, sequential B=1 CFG)",
    )
    preset: Optional[str] = Field(
        default=None,
        description="Optional speed/quality preset: 'fast' (LightX2V 4-step Q4, CFG=1.0, shift=5.0) or 'quality' (standard undistilled 10-step)",
    )
    shift: Optional[float] = Field(
        default=None,
        ge=1.0,
        le=20.0,
        description="Flow matching noise schedule shift (auto: 5.0 for <=480p, 12.0 for 720p+)",
    )
    loras: Optional[List[Dict[str, Any]]] = Field(
        default=None,
        description="Optional list of LoRA dicts [{'path': str, 'strength': float}] applied to all experts",
    )
    loras_high: Optional[List[Dict[str, Any]]] = Field(
        default=None,
        description="Optional LoRAs for Wan2.2 high-noise expert only",
    )
    loras_low: Optional[List[Dict[str, Any]]] = Field(
        default=None,
        description="Optional LoRAs for Wan2.2 low-noise expert only",
    )
    audio: bool = Field(
        default=True,
        description="Enable synchronized audio generation when supported (e.g. LTX-2)",
    )
    pipeline_mode: str = Field(
        default="distilled",
        description="LTX-2 / LTX-2.5 pipeline mode: 'distilled' (fast 8+3 two-stage), 'two_stage' / 'dev', or 'two_stages_hq'",
    )
    spatial_upscaler: Optional[str] = Field(
        default=None,
        description="Optional spatial upscaler weights path for LTX-2 two-stage upsampling",
    )
    low_ram: bool = Field(
        default=True,
        description="Stream transformer blocks from disk for LTX-2.3/2.5 (~13.7 GB at 384p, ~25.5 GB at 720p)",
    )
    tile_frames: int = Field(
        default=1,
        ge=1,
        le=8,
        description="Temporal modality tiling count for LTX-2.3/2.5 (auto-enabled at >=161 frames)",
    )
    tile_spatial: int = Field(
        default=1,
        ge=1,
        le=4,
        description="Spatial modality tiling count for LTX-2.3/2.5 (auto-enabled at >=1080p)",
    )
    tile_overlap: int = Field(
        default=4,
        ge=0,
        le=16,
        description="Modality tile overlap in latent tokens when tiling is enabled",
    )
    response_format: str = Field(
        default="url",
        description="Response format ('url' or 'b64_json')",
    )
    async_mode: bool = Field(
        default=False,
        description="Whether to execute asynchronously and return a task ID immediately",
    )


class VideoMetrics(BaseModel):
    """Performance telemetry and video metadata."""

    generation_time_s: float
    fps_generated: float
    total_frames: int
    peak_memory_gb: float
    resolution: str = "832x480"


class VideoItem(BaseModel):
    """File links or encoded data for generated MP4 videos."""

    video_url: Optional[str] = None
    b64_json: Optional[str] = None


class VideoGenerationResponse(BaseModel):
    """Response payload for POST /v1/video/generations."""

    created: int
    model: Optional[str] = None
    data: List[VideoItem]
    tpm_metrics: VideoMetrics


class VideoTaskStatus(BaseModel):
    """Status and telemetry for asynchronous video generation jobs."""

    task_id: str
    status: str = Field(..., description="Job status: 'pending', 'processing', 'completed', 'failed'")
    model: Optional[str] = None
    progress: float = Field(default=0.0, description="Generation progress fraction (0.0 to 1.0)")
    current_frame: int = Field(default=0, description="Current latent frame completed")
    total_frames: int = Field(default=21, description="Total latent frames to denoise")
    created: int
    prompt: Optional[str] = None
    data: Optional[List[VideoItem]] = None
    tpm_metrics: Optional[VideoMetrics] = None
    error: Optional[str] = None


# ---------------------------------------------------------------------------
# AI Video Director & Cinematographer Schemas
# ---------------------------------------------------------------------------

class AudioTrackConfig(BaseModel):
    """Optional audio/SFX/narration track configuration for AI Video Director."""

    enabled: bool = Field(default=True, description="Enable audio track generation/muxing")
    mode: Literal["tts", "sfx", "file"] = Field(
        default="tts",
        description="Audio source: 'tts' (Chatterbox/Kokoro), 'sfx' (Stable Audio 3 SFX/music), or 'file' (existing audio)",
    )
    timing: Literal["before", "after"] = Field(
        default="after",
        description="When to generate audio relative to video: 'before' (audio-first) or 'after' (video-first)",
    )
    text: Optional[str] = Field(default=None, description="Narration script for mode='tts'")
    prompt: Optional[str] = Field(default=None, description="SFX or ambience prompt for mode='sfx'")
    audio_path: Optional[str] = Field(default=None, description="Local path or /audio/ URL for mode='file'")
    model: Optional[str] = Field(default=None, description="Optional TTS or SFX model repo override")
    voice: Optional[str] = Field(default=None, description="Optional voice preset or reference audio path")
    exaggeration: float = Field(
        default=0.35,
        ge=0.0,
        le=2.0,
        description="TTS expressiveness/cadence (0.1=calm/flat, 0.35-0.55=warm storytelling)",
    )
    auto_write: bool = Field(
        default=False,
        description="Use local LLM to write non-literal narration/SFX copy from the scene prompt",
    )
    narration_style: Literal["poetic", "documentary", "cinematic", "minimal"] = Field(
        default="poetic",
        description="Tone for auto-written voiceover when auto_write=True",
    )
    scene_context: Optional[str] = Field(
        default=None,
        description="Visual scene context for auto_write (auto-populated by Director endpoints)",
    )
    steps: int = Field(default=8, ge=1, le=50, description="Diffusion steps for mode='sfx'")
    seed: Optional[int] = Field(default=None, description="Optional deterministic seed for audio generation")
    volume: float = Field(default=1.0, ge=0.0, le=3.0, description="Audio gain multiplier when muxing")
    fade_out_s: float = Field(default=0.3, ge=0.0, le=3.0, description="Smooth tail fade-out duration in seconds")
    fit_video_to_audio: bool = Field(
        default=False,
        description="When timing='before', auto-size video num_frames to match the audio duration (4n+1 stride)",
    )


class AddAudioToVideoRequest(BaseModel):
    """Request payload for POST /v1/video/director/add_audio."""

    video_path: str = Field(..., description="Existing video path or /videos/... URL")
    audio_config: AudioTrackConfig = Field(..., description="Audio track generation or mux configuration")
    output_name: Optional[str] = Field(default=None, description="Optional output filename stem")


class AddAudioToVideoResponse(BaseModel):
    """Response payload for POST /v1/video/director/add_audio."""

    output_video_url: str
    audio_url: str
    mode: str
    video_duration_s: float
    audio_duration_s: float
    processing_time_s: float
    generated_text: Optional[str] = None


class CinematographyConfig(BaseModel):
    """Cinematographic optical and movement controls."""

    camera_motion: Optional[str] = Field(
        default="static",
        description="Camera movement ('static', 'pan_left', 'pan_right', 'tilt_up', 'tilt_down', 'dolly_in', 'dolly_out', 'orbit_360', 'tracking_shot', 'crane_down', 'handheld')",
    )
    shot_scale: Optional[str] = Field(
        default="medium_shot",
        description="Framing scale ('extreme_wide_shot', 'wide_shot', 'medium_shot', 'close_up', 'extreme_close_up')",
    )
    lens: Optional[str] = Field(
        default="35mm_anamorphic",
        description="Lens characteristics ('24mm_wide', '35mm_anamorphic', '50mm_prime', '85mm_portrait', 'macro')",
    )
    lighting: Optional[str] = Field(
        default="cinematic_natural",
        description="Atmospheric lighting archetype ('cinematic_natural', 'golden_hour', 'cyberpunk_neon', 'moody_noir', 'volumetric_god_rays', 'studio_high_key', 'dramatic_split', 'volumetric_rim')",
    )
    speed: Optional[str] = Field(
        default="normal",
        description="Movement pacing ('slow_motion', 'normal', 'dynamic', 'fast_paced')",
    )


class DirectorTreatment(BaseModel):
    """Structured scene analysis and prompt breakdown generated by the AI Video Director."""

    scene_concept: str = Field(..., description="High-level narrative and conceptual beat of the scene")
    anchor_prompt: str = Field(..., description="Enriched 2D composition prompt targeting Frame 0 keyframe")
    motion_prompt: str = Field(..., description="Kinematic motion and trajectory prompt targeting video diffusion")
    camera_trajectory: str = Field(..., description="Selected camera movement descriptor")
    optical_framing: str = Field(..., description="Selected framing and lens specification")
    lighting_setup: str = Field(..., description="Selected lighting and color tone setup")
    continuity_notes: Optional[str] = Field(default=None, description="Character and environment continuity markers")


class SceneDirectorRequest(BaseModel):
    """Request payload for POST /v1/video/director/scene."""

    scene_prompt: str = Field(..., description="High-level natural language scene description")
    cinematography: Optional[CinematographyConfig] = Field(
        default_factory=CinematographyConfig,
        description="Cinematographic optical and camera motion parameters",
    )
    anchor_model: Optional[str] = Field(
        default_factory=lambda: os.environ.get("TPM_DEFAULT_ANCHOR_MODEL", "OsaurusAI/Qwen-Image-2.1-Turbo-mflux-4bit"),
        description="Image model for Stage 1 keyframing (override via TPM_DEFAULT_ANCHOR_MODEL)",
    )
    video_model: Optional[str] = Field(
        default="mlx-community/Phantom-Wan-1.3B",
        description="Video model for Stage 2 animation ('mlx-community/Phantom-Wan-1.3B', 'wan-ai/Wan2.1-T2V-1.3B-4bit', 'apple/FastFrames-S')",
    )
    num_frames: int = Field(default=81, ge=5, le=481, description="Total video frames (81 = ~5s at 16 fps; 73/121/241 at 24 fps for LTX-2.5)")
    fps: int = Field(default=16, ge=8, le=30, description="Playback fps (default: 16)")
    height: int = Field(default=480, description="Video height (default: 480)")
    width: int = Field(default=832, description="Video width (default: 832)")
    steps: Optional[int] = Field(default=25, ge=1, le=100, description="Diffusion sampling steps")
    seed: Optional[int] = Field(default=None, description="Deterministic seed for reproducibility")
    async_mode: bool = Field(default=False, description="Whether to execute asynchronously")
    parent_shot_id: Optional[str] = Field(
        default=None,
        description="Optional shot ID to maintain multi-shot narrative and character continuity",
    )
    anchor_image_url: Optional[str] = Field(
        default=None,
        description="Optional existing image URL to bypass Stage 1 and animate directly",
    )
    skip_anchor: bool = Field(
        default=False,
        description="Skip Stage 1 anchor image synthesis and run direct Text-to-Video in Stage 2 (recommended for LTX-2.5 T2V)",
    )
    native_audio: bool = Field(
        default=True,
        description="Enable native synchronized audio generation when using LTX-2 / LTX-2.5",
    )
    audio_config: Optional[AudioTrackConfig] = Field(
        default=None,
        description="Optional narration, SFX, or custom audio track orchestrated before or after video",
    )


class SceneDirectorResponse(BaseModel):
    """Response payload for POST /v1/video/director/scene."""

    created: int
    task_id: str
    model: Optional[str] = None
    status: str = Field(..., description="'completed', 'processing', 'failed'")
    stage: str = Field(..., description="Current pipeline stage: 'director_analysis', 'anchor_generation', 'video_generation', 'completed'")
    director_treatment: DirectorTreatment
    anchor_image_url: Optional[str] = None
    video_url: Optional[str] = None
    audio_url: Optional[str] = None
    has_audio: bool = False
    tpm_metrics: Optional[VideoMetrics] = None
    progress: float = 0.0
    error: Optional[str] = None


# ---------------------------------------------------------------------------
# Continuous Video Director Chaining Schemas (10–20+ Seconds)
# ---------------------------------------------------------------------------

class ChainedShot(BaseModel):
    """Individual shot within a multi-shot chained sequence."""

    prompt: str = Field(..., description="Prompt description for this shot")
    camera_motion: Optional[str] = Field(default="static", description="Camera trajectory for this shot")
    shot_scale: Optional[str] = Field(default="medium_shot", description="Framing scale for this shot")
    lighting: Optional[str] = Field(default="cinematic_natural", description="Lighting setup for this shot")
    duration_s: float = Field(default=5.0, ge=1.0, le=10.0, description="Target duration in seconds")
    transition_to_next: str = Field(default="cut", description="Transition into next shot ('cut', 'crossfade', 'whip_pan')")
    continuity_with_previous: bool = Field(
        default=False,
        description="Whether this shot tracks the same subject directly from the preceding shot",
    )
    anchor_image_url: Optional[str] = Field(
        default=None,
        description="Optional verified keyframe image path or URL for two-stage Anchor Image -> I2V on this shot",
    )
    audio_config: Optional[AudioTrackConfig] = Field(
        default=None,
        description="Optional per-shot audio/narration/SFX configuration",
    )


class ChainedDirectorRequest(BaseModel):
    """Request payload for POST /v1/video/director/chain."""

    narrative_concept: str = Field(..., description="High-level story or concept uniting all shots")
    style_prefix: Optional[str] = Field(
        default=None,
        description="Optional visual style prefix placed at the front of every shot prompt (e.g. '90s Dragon Ball Z anime')",
    )
    characters: Optional[Dict[str, str]] = Field(
        default=None,
        description="Optional cast sheet mapping character name -> visual descriptor injected into shots mentioning that character",
    )
    shots: List[ChainedShot] = Field(..., min_length=2, max_length=10, description="List of sequential shots")
    model: Optional[str] = Field(default="PocketAiHub/Wan2.2-T2V-A14B-MLX", description="Video model for synthesis")
    negative_prompt: Optional[str] = Field(
        default=None,
        description="Optional negative prompt applied across all shots to prevent artifacts and bad anatomy",
    )
    resolution: Optional[str] = Field(default="preview", description="Resolution preset ('preview', '480p')")
    fps: int = Field(default=16, ge=8, le=30, description="Playback fps")
    steps: Optional[int] = Field(default=None, ge=1, le=100, description="Optional step override (auto: 4 for preset='fast', 10 otherwise)")
    guidance_scale: Optional[float] = Field(default=None, ge=1.0, le=20.0, description="Optional CFG override (auto: 1.0 for preset='fast', 3.0/4.0 otherwise)")
    profile: str = Field(default="performance")
    preset: Optional[str] = Field(default=None, description="Optional speed/quality preset ('fast' or 'quality')")
    shift: Optional[float] = Field(default=None, ge=1.0, le=20.0)
    loras: Optional[List[Dict[str, Any]]] = Field(default=None)
    loras_high: Optional[List[Dict[str, Any]]] = Field(default=None)
    loras_low: Optional[List[Dict[str, Any]]] = Field(default=None)
    audio: bool = Field(default=True)
    audio_config: Optional[AudioTrackConfig] = Field(
        default=None,
        description="Optional master narration, SFX, or custom audio track orchestrated before or after stitching",
    )
    crossfade_duration_s: float = Field(default=0.5, description="Crossfade duration if transitions use crossfade")
    seed: Optional[int] = Field(default=None)
    async_mode: bool = Field(default=False)



class ChainedShotResult(BaseModel):
    """Metadata for an individual completed shot in the chain."""

    shot_index: int
    prompt: str
    video_url: str
    tail_frame_url: Optional[str] = None
    duration_s: float
    total_frames: int


class ChainedDirectorResponse(BaseModel):
    """Response payload for POST /v1/video/director/chain."""

    created: int
    task_id: str
    status: str = Field(..., description="'completed', 'processing', 'failed'")
    narrative_concept: str
    master_video_url: Optional[str] = None
    audio_url: Optional[str] = None
    has_audio: bool = False
    total_duration_s: float = 0.0
    total_frames: int = 0
    shots: List[ChainedShotResult] = []
    tpm_metrics: Optional[VideoMetrics] = None
    progress: float = 0.0
    error: Optional[str] = None


class TransitionPreviewRequest(BaseModel):
    """Request payload for POST /v1/video/director/preview_transition."""

    clip_a: str = Field(..., description="First video URL, video path, or image path")
    clip_b: str = Field(..., description="Second video URL, video path, or image path")
    transition: str = Field(
        default="fadewhite",
        description="Transition effect: 'fade', 'fadeblack', 'fadewhite', 'dissolve', 'slideleft', 'circlecrop', 'wipeleft'",
    )
    duration_s: float = Field(
        default=0.5,
        ge=0.1,
        le=3.0,
        description="Duration of the transition effect in seconds (default: 0.5s)",
    )
    fps: int = Field(default=16, ge=8, le=30)
    resolution: Optional[str] = Field(default="640x368", description="Target output resolution for preview")


class TransitionPreviewResponse(BaseModel):
    """Response payload for POST /v1/video/director/preview_transition."""

    preview_url: str = Field(..., description="URL to rendered transition preview MP4")
    transition: str
    duration_s: float
    total_frames: int
    rendering_time_ms: float

