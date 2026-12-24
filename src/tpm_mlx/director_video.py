# Copyright © 2026 TPM-MLX Authors. All rights reserved.
# Licensed under the MIT License.

"""AI Video Director & Cinematographer Orchestrator.

Deconstructs natural language scene descriptions into structured cinematic shot treatments:
framing, lens optics, lighting setup, and camera trajectories. Orchestrates a two-stage
keyframe cascade (Scene -> Anchor Image -> Kinematic Video Animation) with sequential
unified memory barriers to stay strictly below 8.0 GB RAM.
"""

from __future__ import annotations

import asyncio
import logging
import os
import shutil
import subprocess
import time
import uuid
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple, Union

import mlx.core as mx

from tpm_mlx import state
from tpm_mlx.schemas.images import ImageGenerationApiRequest
from tpm_mlx.schemas.video import (
    AddAudioToVideoRequest,
    AddAudioToVideoResponse,
    AudioTrackConfig,
    ChainedDirectorRequest,
    ChainedDirectorResponse,
    ChainedShot,
    ChainedShotResult,
    CinematographyConfig,
    DirectorTreatment,
    SceneDirectorRequest,
    SceneDirectorResponse,
    TransitionPreviewRequest,
    TransitionPreviewResponse,
    VideoGenerationRequest,
    VideoMetrics,
)
from tpm_mlx.utils import get_active_memory_gb, reclaim_metal_memory

logger = logging.getLogger(__name__)

# Registry for scene persistence and multi-shot continuity
SCENE_REGISTRY: Dict[str, Dict[str, Any]] = {}

# Transition mappings for ffmpeg xfade
TRANSITION_MAP = {
    "cut": None,
    "crossfade": "fade",
    "fade": "fade",
    "fadewhite": "fadewhite",
    "flash": "fadewhite",
    "fadeblack": "fadeblack",
    "blackout": "fadeblack",
    "slideleft": "slideleft",
    "whip_pan": "slideleft",
    "slideright": "slideright",
    "dissolve": "dissolve",
    "circlecrop": "circlecrop",
    "wipeleft": "wipeleft",
    "wiperight": "wiperight",
}


def get_video_duration(video_path: Path) -> float:
    """Probes the precise duration of a video or audio file using ffprobe."""
    cmd = [
        "ffprobe", "-v", "error", "-show_entries", "format=duration",
        "-of", "default=noprint_wrappers=1:nokey=1", str(video_path)
    ]
    res = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, check=True)
    return float(res.stdout.strip())


def align_frames_to_audio(duration_s: float, fps: int = 16, stride_t: int = 4, min_frames: int = 5, max_frames: int = 320) -> int:
    """Aligns frame count for a target audio duration to Wan2.2 temporal stride (4n + 1)."""
    raw = int(round(max(0.25, duration_s) * fps))
    aligned = max(1, (raw - 1 + stride_t // 2) // stride_t) * stride_t + 1
    return max(min_frames, min(max_frames, aligned))


def _resolve_static_or_local_path(ref: str, static_prefix: str, static_dir: Path) -> Path:
    """Resolves a /videos/... or /audio/... static URL or local filesystem path safely."""
    ref_str = (ref or "").strip()
    if ref_str.startswith(static_prefix):
        rel = ref_str.removeprefix(static_prefix).lstrip("/")
        candidate = (static_dir / rel).resolve()
        if candidate.is_relative_to(static_dir.resolve()) and candidate.is_file():
            return candidate
        raise FileNotFoundError(f"Asset not found or access denied: '{ref}'")
    p = Path(ref_str).expanduser().resolve()
    if p.is_file():
        return p
    alt = (static_dir / ref_str.lstrip("/")).resolve()
    if alt.is_relative_to(static_dir.resolve()) and alt.is_file():
        return alt
    raise FileNotFoundError(f"File not found: '{ref}'")


def mux_audio_into_video(
    video_path: Path,
    audio_path: Path,
    out_path: Path,
    volume: float = 1.0,
    fade_out_s: float = 0.3,
) -> Path:
    """Losslessly muxes audio onto an MP4 video stream (-c:v copy, AAC 192k).

    Pads shorter audio with silence, trims longer audio to the exact video duration,
    and applies a smooth tail fade-out.
    """
    vid_dur = get_video_duration(video_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    filters: List[str] = []
    if abs(volume - 1.0) > 1e-3:
        filters.append(f"volume={volume:.3f}")
    filters.append("apad")
    if fade_out_s > 0.0 and vid_dur > fade_out_s:
        fade_start = max(0.0, vid_dur - fade_out_s)
        filters.append(f"afade=t=out:st={fade_start:.3f}:d={fade_out_s:.3f}")

    cmd = [
        "ffmpeg", "-y", "-loglevel", "error",
        "-i", str(video_path),
        "-i", str(audio_path),
        "-map", "0:v:0",
        "-map", "1:a:0",
        "-c:v", "copy",
        "-c:a", "aac",
        "-b:a", "192k",
        "-af", ",".join(filters),
        "-t", f"{vid_dur:.3f}",
        "-movflags", "+faststart",
        str(out_path),
    ]
    subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=True)
    return out_path


NARRATION_STYLE_GUIDES = {
    "poetic": "Evocative, reflective, restrained. Suggest feeling, memory, or transformation without naming objects literally.",
    "documentary": "Calm, observant, warm (nature-film tone). Emphasize scale, stillness, or passage of time rather than summarizing the frame.",
    "cinematic": "Crisp, spare trailer line. Build intrigue, contrast, or momentum in one tight phrase.",
    "minimal": "Ultra-short whisper of mood — one quiet evocative line, never descriptive.",
}


def estimate_word_budget(duration_s: float, words_per_sec: float = 2.1, min_words: int = 3, max_words: int = 40) -> int:
    """Computes a safe spoken word count budget so narration breathes naturally within duration_s."""
    usable = max(0.8, float(duration_s) - 0.35)
    return max(min_words, min(max_words, int(round(usable * words_per_sec))))


async def write_evocative_audio_copy(
    scene_context: str,
    duration_s: float,
    style: str = "poetic",
    mode: str = "tts",
) -> str:
    """Uses the local LLM engine to draft non-literal narration or atmospheric SFX copy."""
    word_budget = estimate_word_budget(duration_s)
    tone = NARRATION_STYLE_GUIDES.get(style, NARRATION_STYLE_GUIDES["poetic"])

    if mode == "sfx":
        system_prompt = (
            "You are a film sound designer. Given a visual scene description, write ONE concise sound-design prompt "
            "(12 to 24 words) describing atmosphere, acoustic space, and organic texture — not a literal checklist. "
            "No quotes, no preamble."
        )
        user_prompt = f"Scene: {scene_context}\nMood: {tone}\nDuration: {duration_s:.1f}s"
    else:
        system_prompt = (
            f"You are a film voiceover writer. Given a visual scene, write ONE short spoken line (STRICT MAX {word_budget} words) "
            "that adds subtext, emotion, or wonder. NEVER literally describe what is visible on screen (avoid alt-text). "
            "No quotes, no stage directions, no preamble."
        )
        user_prompt = f"Scene: {scene_context}\nTone: {tone}\nTarget length: <= {word_budget} words (~{duration_s:.1f}s)"

    llm_eng = getattr(state, "engine", None)
    if llm_eng is None:
        raise RuntimeError(
            "auto_write=True requires a loaded text LLM in state.engine. "
            "Load an LLM first via POST /v1/load_model or pass an explicit text/prompt."
        )
    loop = asyncio.get_running_loop()

    def _gen():
        prompt_text = f"{system_prompt}\n\n{user_prompt}\nResponse:"
        with state.active_inference("text"):
            chunks = list(
                llm_eng.generate_stream(
                    prompt_text,
                    max_tokens=64,
                    temperature=0.7,
                    show_reasoning=False,
                )
            )
        return "".join(c if isinstance(c, str) else str(c.get("text", "") if isinstance(c, dict) else c) for c in chunks)

    raw = (await loop.run_in_executor(state.mlx_executor, _gen)).strip()
    cleaned = raw.splitlines()[0].strip().strip('"\'“”‘’')
    if mode != "sfx" and cleaned:
        words = cleaned.split()
        if len(words) > word_budget:
            cleaned = " ".join(words[:word_budget]).rstrip(",;:") + "."
    logger.info(f"Auto-wrote {mode} copy ({style}, budget={word_budget}w): '{cleaned}'")
    return cleaned


async def synthesize_director_audio(
    cfg: AudioTrackConfig,
    target_duration_s: Optional[float],
    out_wav: Path,
) -> Tuple[Path, float]:
    """Synthesizes or resolves an audio track according to AudioTrackConfig, then frees GPU memory."""
    import soundfile as sf

    out_wav.parent.mkdir(parents=True, exist_ok=True)
    loop = asyncio.get_running_loop()

    if cfg.mode == "file":
        if not cfg.audio_path:
            raise ValueError("audio_path is required when audio_config.mode='file'.")
        src = _resolve_static_or_local_path(cfg.audio_path, "/audio/", state.audio_dir)
        dur = get_video_duration(src)
        return src, dur

    dur_req = float(target_duration_s) if (target_duration_s and target_duration_s > 0) else 4.0

    if cfg.mode == "tts":
        script = (cfg.text or "").strip()
        if not script and cfg.auto_write and (cfg.scene_context or "").strip():
            script = await write_evocative_audio_copy(
                scene_context=cfg.scene_context.strip(),
                duration_s=dur_req,
                style=cfg.narration_style,
                mode="tts",
            )
            cfg.text = script
        if not script:
            raise ValueError("text is required when audio_config.mode='tts' (or set auto_write=True with scene_context).")
        tts_eng = await state.get_or_load_tts_engine(cfg.model)
        try:
            def _run_tts():
                from tpm_mlx.audio_engine import decode_audio_to_pcm16k_sync

                ref_pcm = None
                voice_val = cfg.voice or "default"
                if cfg.voice and Path(cfg.voice).expanduser().is_file():
                    ref_pcm, _ = decode_audio_to_pcm16k_sync(Path(cfg.voice).expanduser().read_bytes(), cfg.voice)
                    voice_val = "default"
                with state.active_inference("audio_tts"):
                    return tts_eng.synthesize(
                        text=script,
                        voice=voice_val,
                        ref_audio=ref_pcm,
                        exaggeration=float(cfg.exaggeration),
                    )

            pcm, sr, _ = await loop.run_in_executor(state.mlx_executor, _run_tts)
            if pcm.size == 0:
                raise RuntimeError("TTS engine produced empty audio.")
            sf.write(str(out_wav), pcm, sr, format="WAV", subtype="PCM_16")
        finally:
            # Strict memory barrier before video diffusion runs
            state.unload_tts_engine()
            reclaim_metal_memory()
        return out_wav, get_video_duration(out_wav)

    if cfg.mode == "sfx":
        sfx_prompt = (cfg.prompt or cfg.text or "").strip()
        if not sfx_prompt and cfg.auto_write and (cfg.scene_context or "").strip():
            sfx_prompt = await write_evocative_audio_copy(
                scene_context=cfg.scene_context.strip(),
                duration_s=dur_req,
                style=cfg.narration_style,
                mode="sfx",
            )
            cfg.prompt = sfx_prompt
        if not sfx_prompt:
            raise ValueError("prompt is required when audio_config.mode='sfx' (or set auto_write=True with scene_context).")
        sfx_model = cfg.model or "mlx-community/stable-audio-3-small-sfx"

        # Evict heavy engines before loading SFX diffusion model
        if state.video_engine is not None and state.busy_counts.get("video", 0) == 0:
            state.unload_video_engine()
        if state.image_engine is not None and state.busy_counts.get("image", 0) == 0:
            state.unload_image_engine()

        def _run_sfx():
            from tpm_mlx.audio_engine import MLXSFXEngine

            eng = MLXSFXEngine(model_id=sfx_model)
            try:
                with state.active_inference("audio_tts"):
                    return eng.generate(
                        prompt=sfx_prompt,
                        duration=dur_req,
                        steps=cfg.steps,
                        seed=cfg.seed,
                    )
            finally:
                eng.unload()
                del eng
                reclaim_metal_memory()

        pcm, sr, _ = await loop.run_in_executor(state.mlx_executor, _run_sfx)
        if pcm.size == 0:
            raise RuntimeError("SFX engine produced empty audio.")
        sf.write(str(out_wav), pcm, sr, format="WAV", subtype="PCM_16")
        return out_wav, get_video_duration(out_wav)

    raise ValueError(f"Unsupported audio_config.mode: '{cfg.mode}'")


def stitch_sequence_with_transitions(
    shot_paths: List[Path],
    transitions: List[str],
    crossfade_dur: float,
    out_path: Path,
    target_res: str = "640x368",
    fps: int = 16,
) -> None:
    """Stitches multiple shot MP4s using ffmpeg xfade filters or concat demuxer."""
    if not shot_paths:
        return
    if len(shot_paths) == 1:
        shutil.copy2(shot_paths[0], out_path)
        return

    # Check if all transitions are simple cuts
    normalized_transitions = [TRANSITION_MAP.get(t.lower() if t else "cut") for t in transitions]
    has_active_transitions = any(t is not None for t in normalized_transitions)

    if not has_active_transitions:
        # Fast path: concat demuxer copy
        concat_txt = out_path.parent / f"concat_{uuid.uuid4().hex[:8]}.txt"
        with open(concat_txt, "w") as f:
            for sp in shot_paths:
                f.write(f"file '{sp.absolute()}'\n")
        cmd_concat = [
            "ffmpeg", "-y", "-f", "concat", "-safe", "0",
            "-i", str(concat_txt),
            "-c", "copy",
            str(out_path)
        ]
        subprocess.run(cmd_concat, stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=True)
        if concat_txt.exists():
            concat_txt.unlink()
        return

    # Multi-clip xfade path
    durations = [get_video_duration(sp) for sp in shot_paths]
    w, h = target_res.split("x") if "x" in target_res else ("640", "368")

    cmd = ["ffmpeg", "-y"]
    for sp in shot_paths:
        cmd.extend(["-i", str(sp)])

    filter_parts = []
    for i in range(len(shot_paths)):
        filter_parts.append(f"[{i}:v]scale={w}:{h},setsar=1,fps={fps}[v{i}]")

    current_input = "[v0]"
    accum_offset = 0.0

    for i in range(len(shot_paths) - 1):
        trans_name = normalized_transitions[i] or "fadefast"
        dur_i = durations[i]
        trans_dur = min(crossfade_dur, dur_i * 0.4)
        if i == 0:
            offset = dur_i - trans_dur
        else:
            offset = accum_offset + dur_i - trans_dur
        accum_offset = offset

        next_input = f"[v{i+1}]"
        out_label = f"[x{i+1:02d}]" if i < len(shot_paths) - 2 else "[outv]"
        filter_parts.append(
            f"{current_input}{next_input}xfade=transition={trans_name}:duration={trans_dur:.2f}:offset={offset:.2f}{out_label}"
        )
        current_input = out_label

    filter_complex = ";".join(filter_parts)
    cmd.extend([
        "-filter_complex", filter_complex,
        "-map", "[outv]",
        "-c:v", "libx264",
        "-pix_fmt", "yuv420p",
        str(out_path)
    ])
    subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=True)


# Cinematography Trajectory & Optics Dictionary
CINEMA_TRAJECTORIES = {
    "static": "locked-off static tripod camera, pure subject motion without camera translation",
    "pan_left": "smooth cinematic pan to the left, sweeping across the horizon",
    "pan_right": "smooth cinematic pan to the right, revealing the expansive scene",
    "tilt_up": "gradual vertical tilt upwards, capturing vertical scale and elevation",
    "tilt_down": "steady vertical tilt downwards, establishing ground perspective",
    "dolly_in": "slow controlled dolly push-in towards the central subject, building dramatic tension",
    "dolly_out": "smooth dolly pull-back revealing surrounding spatial context",
    "orbit_360": "fluid 360-degree orbital camera rotation circling around the focal subject",
    "tracking_shot": "dynamic camera tracking parallel to subject motion with cinematic depth",
    "crane_down": "high-angle sweeping crane shot descending smoothly into the environment",
    "handheld": "immersive handheld camera motion with subtle organic micro-shakes and natural jitter",
}

CINEMA_FRAMINGS = {
    "extreme_wide_shot": "extreme wide establishing landscape shot, massive scale, deep environment",
    "wide_shot": "wide full-body shot displaying complete subject in environmental context",
    "medium_shot": "cinematic medium waist-up framing, balanced subject expression and gesture",
    "close_up": "intimate close-up shot focused on facial performance, intense gaze, and fine details",
    "extreme_close_up": "extreme macro close-up emphasizing hyper-fine texture, eyes, and micro-expressions",
}

CINEMA_LENSES = {
    "24mm_wide": "24mm wide-angle prime lens, expansive field of view, subtle perspective exaggeration",
    "35mm_anamorphic": "35mm anamorphic cinema lens, natural widescreen aesthetic, horizontal flare, oval bokeh",
    "50mm_prime": "50mm standard focal length, zero distortion, natural human eye perspective",
    "85mm_portrait": "85mm portrait telephoto lens, shallow depth of field, creamy background blur",
    "macro": "macro cinema lens, ultra-shallow focal plane, microscopic texture clarity",
}

CINEMA_LIGHTING = {
    "cinematic_natural": "naturalistic diffused cinematic lighting with balanced dynamic range",
    "golden_hour": "warm low-angle golden hour sunlight, rich amber highlights, long soft shadows",
    "cyberpunk_neon": "high-contrast dual neon illumination, vivid cyan and magenta edge rim lights",
    "moody_noir": "moody chiaroscuro noir lighting, dramatic deep shadows, specular highlights",
    "volumetric_god_rays": "volumetric atmospheric god rays cutting through haze and dust particles",
    "studio_high_key": "pristine studio three-point lighting, clean key light, soft fill, crisp rim separation",
    "dramatic_split": "high-contrast split lighting with opposing warm golden and cool violet energy glows, intense rim highlights and deep shadows",
    "volumetric_rim": "intense backlit volumetric rim lighting carving crisp silhouettes through smoke and energy sparks",
}


def _resolve_cinema_term(
    table: Dict[str, str],
    key: Optional[str],
    default_key: str,
    field_name: str,
) -> str:
    """Looks up a cinematography preset key and warns instead of silently falling back."""
    if not key:
        return table[default_key]
    if key in table:
        return table[key]
    logger.warning(
        f"Unknown cinematography {field_name}='{key}'; falling back to '{default_key}'. "
        f"Valid options: {sorted(table.keys())}"
    )
    return table[default_key]


def compose_chained_shot_prompt(
    shot: ChainedShot,
    style_prefix: Optional[str] = None,
    characters: Optional[Dict[str, str]] = None,
    is_continuation: bool = False,
) -> str:
    """Builds a style-first prompt for a chained shot with cast-sheet continuity injection."""
    import re

    cam_desc = _resolve_cinema_term(CINEMA_TRAJECTORIES, shot.camera_motion, "static", "camera_motion")
    frame_desc = _resolve_cinema_term(CINEMA_FRAMINGS, shot.shot_scale, "medium_shot", "shot_scale")
    light_desc = _resolve_cinema_term(CINEMA_LIGHTING, shot.lighting, "cinematic_natural", "lighting")

    parts: List[str] = []
    if style_prefix and style_prefix.strip():
        parts.append(style_prefix.strip().rstrip(",."))

    parts.append(shot.prompt.strip().rstrip("."))

    # Inject cast-sheet descriptors for any characters mentioned in this shot
    if characters:
        lower_prompt = shot.prompt.lower()
        cast_clauses: List[str] = []
        for name, desc in characters.items():
            if not name or not desc:
                continue
            pattern = r"\b" + re.escape(name.strip().lower()) + r"\b"
            if re.search(pattern, lower_prompt):
                cast_clauses.append(f"{name.strip()} ({desc.strip().rstrip('.,')})")
        if cast_clauses:
            parts.append("Character appearance: " + "; ".join(cast_clauses))

    # Place framing/camera/lighting AFTER style & subject so style tokens stay dominant
    parts.append(f"{frame_desc}, {cam_desc}, {light_desc}")

    if is_continuation:
        parts.append("Maintaining exact visual continuity with the preceding shot")

    return ". ".join(parts) + "."


def distill_director_treatment(
    scene_prompt: str,
    cinema: CinematographyConfig,
    parent_shot_context: Optional[Dict[str, Any]] = None,
) -> DirectorTreatment:
    """Synthesizes structured Director and Cinematographer breakdown for the scene."""
    cam_desc = CINEMA_TRAJECTORIES.get(cinema.camera_motion or "static", CINEMA_TRAJECTORIES["static"])
    frame_desc = CINEMA_FRAMINGS.get(cinema.shot_scale or "medium_shot", CINEMA_FRAMINGS["medium_shot"])
    lens_desc = CINEMA_LENSES.get(cinema.lens or "35mm_anamorphic", CINEMA_LENSES["35mm_anamorphic"])
    light_desc = CINEMA_LIGHTING.get(cinema.lighting or "cinematic_natural", CINEMA_LIGHTING["cinematic_natural"])
    speed_tag = f"pacing: {cinema.speed or 'normal'}"

    # Check continuity with parent shot if present
    continuity_clause = ""
    if parent_shot_context:
        char_desc = parent_shot_context.get("character_desc", "")
        if char_desc:
            continuity_clause = f", maintaining identical character appearance: {char_desc}"

    # 1. Anchor Keyframe Prompt (Stage 1: 2D Composition & Photorealism)
    anchor_prompt = (
        f"Masterpiece 8k cinematic shot, {frame_desc}, {scene_prompt}{continuity_clause}. "
        f"Captured on {lens_desc}, {light_desc}. "
        f"Impeccable facial anatomy, photorealistic textures, hyper-detailed composition, pristine cinematic color grading."
    )

    # 2. Kinematic Motion Prompt (Stage 2: Video Physics & Trajectory)
    motion_prompt = (
        f"{cam_desc}, {speed_tag}. "
        f"{scene_prompt}. "
        f"Fluid dynamic physical motion, organic cloth and hair flutter, realistic velocity and lighting shifts."
    )

    return DirectorTreatment(
        scene_concept=f"Cinematic {cinema.shot_scale or 'medium'} sequence with {cinema.camera_motion or 'static'} camera dynamics",
        anchor_prompt=anchor_prompt,
        motion_prompt=motion_prompt,
        camera_trajectory=cam_desc,
        optical_framing=f"{frame_desc}, {lens_desc}",
        lighting_setup=light_desc,
        continuity_notes=f"Linked to shot {parent_shot_context.get('shot_id')}" if parent_shot_context else "Standalone scene",
    )


class SceneDirectorPipeline:
    """Orchestrates two-stage Scene-to-Video generation with strict memory management."""

    def __init__(self):
        self.active_tasks: Dict[str, SceneDirectorResponse] = {}
        # Strict FIFO lock so overlapping async Scene Director jobs never leapfrog Stage 1 / Stage 2
        self._pipeline_lock = asyncio.Lock()
        self._cancelled_tasks: set[str] = set()

    def request_cancel(self, task_id: str) -> None:
        """Marks a queued or running Director task for cooperative cancellation."""
        self._cancelled_tasks.add(task_id)
        logger.info(f"Cancellation requested for Director task '{task_id}'.")

    def is_cancelled(self, task_id: Optional[str]) -> bool:
        return bool(task_id and task_id in self._cancelled_tasks)

    def _clear_cancel(self, task_id: Optional[str]) -> None:
        if task_id:
            self._cancelled_tasks.discard(task_id)

    async def execute_scene(
        self,
        req: SceneDirectorRequest,
        task_id: Optional[str] = None,
        progress_cb: Optional[Callable[[float, str], None]] = None,
    ) -> SceneDirectorResponse:
        """Executes the full two-stage generation pipeline (strictly serialized FIFO)."""
        if self._pipeline_lock.locked():
            logger.info(f"Scene Director job '{task_id or 'sync'}' queued behind active GPU job...")
            if progress_cb:
                progress_cb(0.02, "queued")
        async with self._pipeline_lock:
            return await self._execute_scene_locked(req, task_id=task_id, progress_cb=progress_cb)

    async def _execute_scene_locked(
        self,
        req: SceneDirectorRequest,
        task_id: Optional[str] = None,
        progress_cb: Optional[Callable[[float, str], None]] = None,
    ) -> SceneDirectorResponse:
        shot_id = task_id or f"shot_{int(time.time())}_{uuid.uuid4().hex[:8]}"
        t_start = time.perf_counter()

        cinema = req.cinematography or CinematographyConfig()
        parent_ctx = SCENE_REGISTRY.get(req.parent_shot_id) if req.parent_shot_id else None

        # Stage 0: AI Director Treatment
        logger.info(f"AI Director analyzing scene intent for shot '{shot_id}'...")
        treatment = distill_director_treatment(req.scene_prompt, cinema, parent_ctx)

        resp = SceneDirectorResponse(
            created=int(time.time()),
            task_id=shot_id,
            model=req.video_model,
            status="processing",
            stage="anchor_generation",
            director_treatment=treatment,
            anchor_image_url=req.anchor_image_url,
            progress=0.1,
        )
        self.active_tasks[shot_id] = resp
        if progress_cb:
            progress_cb(0.1, "Director Analysis Complete")

        loop = asyncio.get_running_loop()

        # Optional Audio-First Stage (timing="before")
        audio_cfg = getattr(req, "audio_config", None)
        if audio_cfg and not audio_cfg.scene_context:
            audio_cfg.scene_context = req.scene_prompt
        pre_audio_path: Optional[Path] = None
        target_num_frames = req.num_frames
        if audio_cfg and audio_cfg.enabled and audio_cfg.timing == "before":
            logger.info(f"Audio-First Stage (before video): mode='{audio_cfg.mode}'...")
            audio_wav = state.audio_dir / f"director_{shot_id}.wav"
            pre_audio_path, audio_dur = await synthesize_director_audio(
                audio_cfg,
                target_duration_s=req.num_frames / max(req.fps, 1),
                out_wav=audio_wav,
            )
            resp.audio_url = f"/audio/{pre_audio_path.name}" if pre_audio_path.parent.resolve() == state.audio_dir.resolve() else None
            if audio_cfg.fit_video_to_audio and audio_dur > 0:
                target_num_frames = align_frames_to_audio(audio_dur, fps=req.fps)
                logger.info(f"fit_video_to_audio: aligned num_frames {req.num_frames} -> {target_num_frames} ({audio_dur:.2f}s audio)")

        # Stage 1: Anchor Keyframe Generation
        if self.is_cancelled(shot_id):
            self._clear_cancel(shot_id)
            resp.status = "cancelled"
            resp.stage = "cancelled"
            return resp
        anchor_image_path = None
        if getattr(req, "skip_anchor", False) and not req.anchor_image_url:
            logger.info("skip_anchor=True: Bypassing Stage 1 anchor keyframing for direct T2V synthesis.")
            resp.progress = 0.4
        elif req.anchor_image_url:
            logger.info(f"Using user-supplied anchor image: {req.anchor_image_url}")
            anchor_image_path = req.anchor_image_url
            resp.anchor_image_url = req.anchor_image_url
            resp.progress = 0.4
        else:
            logger.info(f"Executing Stage 1 (Anchor Keyframe Generation) using {req.anchor_model}...")
            if progress_cb:
                progress_cb(0.2, f"Synthesizing Anchor Keyframe ({req.anchor_model})")

            # Load image engine
            img_engine = await state.get_or_load_image_engine(req.anchor_model)

            def _run_anchor():
                with state.active_inference("image"):
                    out_name = f"anchor_{shot_id}.png"
                    out_path = state.images_dir / out_name
                    # Save anchor frame
                    img_res = img_engine.generate(
                        prompt=treatment.anchor_prompt,
                        size=f"{req.width}x{req.height}",
                        seed=req.seed,
                        output_path=out_path,
                    )
                    return out_path

            anchor_image_path = await loop.run_in_executor(state.mlx_executor, _run_anchor)
            resp.anchor_image_url = f"/images/{anchor_image_path.name}"
            resp.progress = 0.4
            logger.info(f"Stage 1 anchor frame generated at {anchor_image_path} ({get_active_memory_gb():.2f} GB RAM).")

            # -------------------------------------------------------------
            # MEMORY GATE: Evict Image Engine & Reclaim Metal Unified Memory
            # -------------------------------------------------------------
            logger.info("Engaging Memory Gate: Evicting Image Engine to clear RAM before video diffusion...")
            state.unload_image_engine()
            reclaim_metal_memory()
            logger.info(f"Memory Gate cleared: Active memory at {get_active_memory_gb():.2f} GB RAM.")

        # Stage 2: Kinematic Video Synthesis
        if self.is_cancelled(shot_id):
            self._clear_cancel(shot_id)
            resp.status = "cancelled"
            resp.stage = "cancelled"
            return resp
        resp.stage = "video_generation"
        if progress_cb:
            progress_cb(0.5, f"Synthesizing Kinematic Video ({req.video_model})")
        logger.info(f"Executing Stage 2 (Video Animation) using {req.video_model}...")

        vid_engine = await state.get_or_load_video_engine(req.video_model)

        from tpm_mlx.engine_video import is_ltx2_model

        is_ltx = is_ltx2_model(req.video_model)
        ltx_native_audio = bool(is_ltx and getattr(req, "native_audio", True))

        def _run_video():
            with state.active_inference("video"):
                vid_req = VideoGenerationRequest(
                    model=req.video_model,
                    prompt=treatment.motion_prompt,
                    image_url=str(anchor_image_path) if anchor_image_path else None,
                    num_frames=target_num_frames,
                    fps=req.fps,
                    width=req.width,
                    height=req.height,
                    steps=None if (is_ltx and req.steps == 25) else (req.steps or 25),
                    seed=req.seed,
                    audio=ltx_native_audio,
                )
                vid_res = vid_engine.generate(vid_req, task_id=shot_id)
                return vid_res

        vid_response = await loop.run_in_executor(state.mlx_executor, _run_video)
        if ltx_native_audio:
            resp.has_audio = True

        # Stage 3: Completion & Telemetry
        elapsed = time.perf_counter() - t_start
        fps_gen = req.num_frames / max(elapsed, 0.001)
        peak_mem = get_active_memory_gb()

        video_url = vid_response.data[0].video_url if vid_response.data else None

        # Optional Audio-After Stage (timing="after") or mux pre-generated audio (timing="before")
        final_audio_path: Optional[Path] = pre_audio_path
        if audio_cfg and audio_cfg.enabled and video_url:
            src_vid = state.videos_dir / Path(video_url).name
            if audio_cfg.timing == "after":
                logger.info(f"Post-Video Audio Stage (after video): mode='{audio_cfg.mode}'...")
                state.unload_video_engine()
                reclaim_metal_memory()
                vid_dur = get_video_duration(src_vid) if src_vid.exists() else (target_num_frames / max(req.fps, 1))
                audio_wav = state.audio_dir / f"director_{shot_id}.wav"
                final_audio_path, _ = await synthesize_director_audio(
                    audio_cfg,
                    target_duration_s=vid_dur,
                    out_wav=audio_wav,
                )
                resp.audio_url = f"/audio/{final_audio_path.name}" if final_audio_path.parent.resolve() == state.audio_dir.resolve() else None

            if final_audio_path and final_audio_path.exists() and src_vid.exists():
                muxed_name = f"av_{src_vid.name}"
                muxed_path = state.videos_dir / muxed_name
                mux_audio_into_video(
                    src_vid,
                    final_audio_path,
                    muxed_path,
                    volume=audio_cfg.volume,
                    fade_out_s=audio_cfg.fade_out_s,
                )
                video_url = f"/videos/{muxed_name}"
                resp.has_audio = True

        metrics = VideoMetrics(
            generation_time_s=round(elapsed, 2),
            fps_generated=round(fps_gen, 2),
            total_frames=target_num_frames,
            peak_memory_gb=round(peak_mem, 2),
            resolution=f"{req.width}x{req.height}",
        )

        resp.status = "completed"
        resp.stage = "completed"
        resp.video_url = video_url
        resp.tpm_metrics = metrics
        resp.progress = 1.0

        # Save scene context in registry for multi-shot continuity
        SCENE_REGISTRY[shot_id] = {
            "shot_id": shot_id,
            "anchor_image_url": resp.anchor_image_url,
            "video_url": video_url,
            "treatment": treatment.model_dump(),
            "character_desc": req.scene_prompt,
            "seed": req.seed,
            "timestamp": int(time.time()),
        }

        if progress_cb:
            progress_cb(1.0, f"Completed in {elapsed:.2f}s")
        logger.info(f"Scene Director shot '{shot_id}' finished in {elapsed:.2f}s (peak memory {peak_mem:.2f} GB).")
        return resp

    async def execute_chained_sequence(
        self,
        req: ChainedDirectorRequest,
        task_id: Optional[str] = None,
        progress_cb: Optional[Callable[[float, str], None]] = None,
    ) -> ChainedDirectorResponse:
        """Executes a multi-shot chained cinematic sequence (strictly serialized FIFO)."""
        if self._pipeline_lock.locked():
            logger.info(f"Chained Director job '{task_id or 'sync'}' queued behind active GPU job...")
            if progress_cb:
                progress_cb(0.01, "queued")
        async with self._pipeline_lock:
            return await self._execute_chained_sequence_locked(req, task_id=task_id, progress_cb=progress_cb)

    async def _execute_chained_sequence_locked(
        self,
        req: ChainedDirectorRequest,
        task_id: Optional[str] = None,
        progress_cb: Optional[Callable[[float, str], None]] = None,
    ) -> ChainedDirectorResponse:
        chain_id = task_id or f"chain_{int(time.time())}_{uuid.uuid4().hex[:8]}"
        t_start = time.perf_counter()
        total_shots = len(req.shots)
        logger.info(f"Executing AI Director Chained Sequence '{chain_id}' ({total_shots} shots, concept='{req.narrative_concept}')...")

        loop = asyncio.get_running_loop()

        # Optional master Audio-First Stage (timing="before")
        master_audio_cfg = getattr(req, "audio_config", None)
        if master_audio_cfg and not master_audio_cfg.scene_context:
            master_audio_cfg.scene_context = req.narrative_concept + ". " + " | ".join(s.prompt for s in req.shots)
        pre_master_audio: Optional[Path] = None
        master_audio_url: Optional[str] = None
        if master_audio_cfg and master_audio_cfg.enabled and master_audio_cfg.timing == "before":
            logger.info(f"Chained Audio-First Stage (before video): mode='{master_audio_cfg.mode}'...")
            total_planned_dur = sum(s.duration_s for s in req.shots)
            wav_path = state.audio_dir / f"chain_{chain_id}.wav"
            pre_master_audio, _ = await synthesize_director_audio(
                master_audio_cfg,
                target_duration_s=total_planned_dur,
                out_wav=wav_path,
            )
            if pre_master_audio.parent.resolve() == state.audio_dir.resolve():
                master_audio_url = f"/audio/{pre_master_audio.name}"

        vid_engine = await state.get_or_load_video_engine(req.model)

        shot_results: List[ChainedShotResult] = []
        previous_tail_image_path: Optional[Path] = None
        max_peak_mem_gb = 0.0

        for idx, shot in enumerate(req.shots):
            if self.is_cancelled(chain_id):
                self._clear_cancel(chain_id)
                logger.info(f"Chained sequence '{chain_id}' cancelled before shot {idx+1}/{total_shots}.")
                return ChainedDirectorResponse(
                    created=int(time.time()),
                    task_id=chain_id,
                    status="cancelled",
                    narrative_concept=req.narrative_concept,
                    shots=shot_results,
                    total_frames=sum(s.total_frames for s in shot_results),
                    total_duration_s=round(sum(s.duration_s for s in shot_results), 2),
                    progress=round(idx / max(total_shots, 1), 2),
                )
            shot_task_id = f"{chain_id}_shot_{idx+1:02d}"
            pct_base = idx / total_shots
            if progress_cb:
                progress_cb(pct_base, f"Synthesizing Shot {idx+1}/{total_shots}: {shot.prompt[:40]}...")

            target_frames = int(round(shot.duration_s * req.fps))
            stride_t = 4
            target_frames = max(1, (target_frames - 1 + stride_t // 2) // stride_t) * stride_t + 1

            is_continuation = idx > 0 and getattr(shot, "continuity_with_previous", False)
            shot_prompt = compose_chained_shot_prompt(
                shot=shot,
                style_prefix=getattr(req, "style_prefix", None),
                characters=getattr(req, "characters", None),
                is_continuation=is_continuation,
            )

            # Explicit per-shot anchor image overrides continuity tail frame
            explicit_anchor = getattr(shot, "anchor_image_url", None)
            anchor_for_shot: Optional[Union[str, Path]] = (
                explicit_anchor if explicit_anchor else (previous_tail_image_path if is_continuation else None)
            )

            def _run_shot(
                p_img=anchor_for_shot,
                s_id=shot_task_id,
                p_str=shot_prompt,
                f_cnt=target_frames,
                s_idx=idx,
            ):
                import mlx.core as mx
                mx.set_default_device(mx.gpu)
                with state.active_inference("video"):
                    v_req = VideoGenerationRequest(
                        model=req.model,
                        prompt=p_str,
                        negative_prompt=getattr(req, "negative_prompt", None),
                        image_url=str(p_img) if p_img else None,
                        resolution=req.resolution,
                        num_frames=f_cnt,
                        fps=req.fps,
                        steps=req.steps,
                        guidance_scale=req.guidance_scale,
                        profile=req.profile,
                        preset=getattr(req, "preset", None),
                        shift=getattr(req, "shift", None),
                        loras=getattr(req, "loras", None),
                        loras_high=getattr(req, "loras_high", None),
                        loras_low=getattr(req, "loras_low", None),
                        audio=bool(getattr(req, "audio", True)),
                        seed=(req.seed + s_idx) if req.seed is not None else None,
                    )
                    return vid_engine.generate(v_req, task_id=s_id)


            shot_resp = await loop.run_in_executor(state.mlx_executor, _run_shot)
            video_rel_url = shot_resp.data[0].video_url
            shot_mp4_path = state.videos_dir / Path(video_rel_url).name if video_rel_url else None

            # Extract tail frame using ffmpeg for next shot's continuity anchor
            tail_img_name = f"tail_{chain_id}_shot_{idx+1:02d}.png"
            tail_img_path = state.images_dir / tail_img_name

            if shot_mp4_path and shot_mp4_path.exists():
                cmd = [
                    "ffmpeg", "-y", "-sseof", "-0.1",
                    "-i", str(shot_mp4_path),
                    "-vframes", "1",
                    str(tail_img_path)
                ]
                subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=True)
                previous_tail_image_path = tail_img_path
            else:
                previous_tail_image_path = None

            actual_frames = shot_resp.tpm_metrics.total_frames
            if shot_resp.tpm_metrics and shot_resp.tpm_metrics.peak_memory_gb:
                max_peak_mem_gb = max(max_peak_mem_gb, float(shot_resp.tpm_metrics.peak_memory_gb))
            shot_dur = actual_frames / req.fps
            shot_results.append(
                ChainedShotResult(
                    shot_index=idx + 1,
                    prompt=shot.prompt,
                    video_url=video_rel_url,
                    tail_frame_url=f"/images/{tail_img_name}" if tail_img_path.exists() else None,
                    duration_s=round(shot_dur, 2),
                    total_frames=actual_frames,
                )
            )

            # Sequential Memory Barrier between shots
            reclaim_metal_memory()

        # Stitch all shots into master video
        if progress_cb:
            progress_cb(0.95, "Stitching Master Video with Transitions...")

        master_name = f"master_{chain_id}.mp4"
        master_mp4_path = state.videos_dir / master_name

        shot_paths = [state.videos_dir / Path(s_res.video_url).name for s_res in shot_results]
        transitions = [s.transition_to_next for s in req.shots[:-1]]
        target_res = shot_resp.tpm_metrics.resolution if (shot_results and shot_resp and shot_resp.tpm_metrics) else (req.resolution or "640x368")
        if target_res == "preview":
            target_res = "640x368"
        elif target_res == "480p":
            target_res = "832x480"

        stitch_sequence_with_transitions(
            shot_paths=shot_paths,
            transitions=transitions,
            crossfade_dur=req.crossfade_duration_s,
            out_path=master_mp4_path,
            target_res=target_res,
            fps=req.fps,
        )

        # Optional master Audio-After Stage (timing="after") or mux pre-generated audio (timing="before")
        final_master_url = f"/videos/{master_name}"
        master_has_audio = False
        final_master_audio: Optional[Path] = pre_master_audio
        if master_audio_cfg and master_audio_cfg.enabled and master_mp4_path.exists():
            if master_audio_cfg.timing == "after":
                logger.info(f"Chained Post-Video Audio Stage (after video): mode='{master_audio_cfg.mode}'...")
                state.unload_video_engine()
                reclaim_metal_memory()
                master_dur = get_video_duration(master_mp4_path)
                wav_path = state.audio_dir / f"chain_{chain_id}.wav"
                final_master_audio, _ = await synthesize_director_audio(
                    master_audio_cfg,
                    target_duration_s=master_dur,
                    out_wav=wav_path,
                )
                if final_master_audio.parent.resolve() == state.audio_dir.resolve():
                    master_audio_url = f"/audio/{final_master_audio.name}"

            if final_master_audio and final_master_audio.exists():
                av_master_name = f"av_{master_name}"
                av_master_path = state.videos_dir / av_master_name
                mux_audio_into_video(
                    master_mp4_path,
                    final_master_audio,
                    av_master_path,
                    volume=master_audio_cfg.volume,
                    fade_out_s=master_audio_cfg.fade_out_s,
                )
                final_master_url = f"/videos/{av_master_name}"
                master_has_audio = True

        total_elapsed = time.perf_counter() - t_start
        total_frames_all = sum(s.total_frames for s in shot_results)
        total_dur_all = round(total_frames_all / req.fps, 2)
        peak_mem = max_peak_mem_gb if max_peak_mem_gb > 0.0 else get_active_memory_gb()

        master_metrics = VideoMetrics(
            generation_time_s=round(total_elapsed, 2),
            fps_generated=round(total_frames_all / max(total_elapsed, 0.001), 2),
            total_frames=total_frames_all,
            peak_memory_gb=round(peak_mem, 2),
            resolution=target_res,
        )

        if progress_cb:
            progress_cb(1.0, f"Completed in {total_elapsed:.1f}s")

        return ChainedDirectorResponse(
            created=int(time.time()),
            task_id=chain_id,
            status="completed",
            narrative_concept=req.narrative_concept,
            master_video_url=final_master_url,
            audio_url=master_audio_url,
            has_audio=master_has_audio,
            total_duration_s=total_dur_all,
            total_frames=total_frames_all,
            shots=shot_results,
            tpm_metrics=master_metrics,
            progress=1.0,
        )

    def preview_transition(
        self,
        req: TransitionPreviewRequest,
    ) -> TransitionPreviewResponse:
        """Renders an instant preview of a transition between two video clips or images."""
        t0 = time.perf_counter()
        preview_name = f"preview_trans_{int(time.time())}_{uuid.uuid4().hex[:8]}.mp4"
        out_path = state.videos_dir / preview_name

        def _resolve_input(clip_str: str) -> Path:
            if clip_str.startswith("/videos/"):
                return state.videos_dir / Path(clip_str).name
            if clip_str.startswith("/images/"):
                return state.images_dir / Path(clip_str).name
            p = Path(clip_str)
            if p.exists():
                return p
            if (state.videos_dir / clip_str).exists():
                return state.videos_dir / clip_str
            if (state.images_dir / clip_str).exists():
                return state.images_dir / clip_str
            return p

        p_a = _resolve_input(req.clip_a)
        p_b = _resolve_input(req.clip_b)
        if not p_a.exists():
            raise FileNotFoundError(f"Clip A not found: {req.clip_a} (resolved: {p_a})")
        if not p_b.exists():
            raise FileNotFoundError(f"Clip B not found: {req.clip_b} (resolved: {p_b})")

        is_a_img = p_a.suffix.lower() in (".png", ".jpg", ".jpeg", ".webp")
        is_b_img = p_b.suffix.lower() in (".png", ".jpg", ".jpeg", ".webp")

        res_str = req.resolution or "640x368"
        if res_str == "preview":
            res_str = "640x368"
        elif res_str == "480p":
            res_str = "832x480"
        w, h = res_str.split("x") if "x" in res_str else ("640", "368")

        trans_name = TRANSITION_MAP.get(req.transition.lower(), "fadewhite") or "fade"
        trans_dur = req.duration_s

        cmd = ["ffmpeg", "-y"]
        if is_a_img:
            cmd.extend(["-loop", "1", "-t", f"{trans_dur + 0.8:.2f}", "-i", str(p_a)])
        else:
            cmd.extend(["-i", str(p_a)])

        if is_b_img:
            cmd.extend(["-loop", "1", "-t", f"{trans_dur + 0.8:.2f}", "-i", str(p_b)])
        else:
            cmd.extend(["-i", str(p_b)])

        dur_a = (trans_dur + 0.8) if is_a_img else get_video_duration(p_a)
        offset = max(0.1, dur_a - trans_dur)

        filter_str = (
            f"[0:v]scale={w}:{h},setsar=1,fps={req.fps}[v0];"
            f"[1:v]scale={w}:{h},setsar=1,fps={req.fps}[v1];"
            f"[v0][v1]xfade=transition={trans_name}:duration={trans_dur:.2f}:offset={offset:.2f}[outv]"
        )
        cmd.extend([
            "-filter_complex", filter_str,
            "-map", "[outv]",
            "-c:v", "libx264",
            "-pix_fmt", "yuv420p",
            str(out_path)
        ])
        subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=True)

        render_ms = round((time.perf_counter() - t0) * 1000, 2)
        total_dur = get_video_duration(out_path)
        total_frames = int(round(total_dur * req.fps))

        return TransitionPreviewResponse(
            preview_url=f"/videos/{preview_name}",
            transition=req.transition,
            duration_s=round(total_dur, 2),
            total_frames=total_frames,
            rendering_time_ms=render_ms,
        )

    async def add_audio_to_video(
        self,
        req: AddAudioToVideoRequest,
    ) -> AddAudioToVideoResponse:
        """Generates (or resolves) an audio track and muxes it losslessly onto an existing video."""
        t0 = time.perf_counter()
        vid_path = _resolve_static_or_local_path(req.video_path, "/videos/", state.videos_dir)
        vid_dur = get_video_duration(vid_path)

        stem = req.output_name or f"av_{vid_path.stem}_{uuid.uuid4().hex[:6]}"
        audio_wav = state.audio_dir / f"{stem}.wav"
        out_mp4 = state.videos_dir / f"{stem}.mp4"

        audio_path, audio_dur = await synthesize_director_audio(
            req.audio_config,
            target_duration_s=vid_dur,
            out_wav=audio_wav,
        )
        mux_audio_into_video(
            vid_path,
            audio_path,
            out_mp4,
            volume=req.audio_config.volume,
            fade_out_s=req.audio_config.fade_out_s,
        )
        elapsed_s = round(time.perf_counter() - t0, 2)
        return AddAudioToVideoResponse(
            output_video_url=f"/videos/{out_mp4.name}",
            audio_url=f"/audio/{audio_path.name}" if audio_path.parent.resolve() == state.audio_dir.resolve() else str(audio_path),
            mode=req.audio_config.mode,
            video_duration_s=round(vid_dur, 2),
            audio_duration_s=round(audio_dur, 2),
            processing_time_s=elapsed_s,
            generated_text=(req.audio_config.text if req.audio_config.mode == "tts" else req.audio_config.prompt),
        )

