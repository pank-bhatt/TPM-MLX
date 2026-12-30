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
import base64
import json
import logging
import mimetypes
import os
import re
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
    StoryboardRequest,
    StoryboardResponse,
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

CINEMA_ANGLES = {
    "eye_level": "eye-level viewpoint",
    "front_facing": "front-facing angle",
    "low_angle": "low-angle upward perspective lending scale and presence",
    "high_angle": "high-angle downward perspective",
    "over_the_shoulder": "over-the-shoulder perspective",
    "side_view": "side-profile viewpoint",
    "top_down": "overhead top-down bird's-eye angle",
    "dutch_angle": "tilted Dutch-angle composition adding kinetic unease",
}

CINEMA_SPEEDS = {
    "slow_motion": "unfolding in poised slow motion with lingering physical detail",
    "normal": "moving with natural real-time momentum and grounded physics",
    "dynamic": "driven by fluid dynamic physical motion with crisp momentum",
    "fast_paced": "propelled by brisk, energetic motion and rapid visual rhythm",
}

CINEMA_STYLES = {
    "photorealistic": "Live-action photorealistic cinema",
    "35mm_film": "Tactile 35mm celluloid film aesthetic with organic grain and rich color depth",
    "ghibli_anime": "Hand-painted Studio Ghibli-inspired 2D animation with lush brushwork and luminous skies",
    "noir_cinema": "High-contrast monochrome neo-noir cinematography with sculpted shadows",
    "documentary": "Intimate observational documentary cinema with natural handheld realism",
    "stop_motion": "Tactile miniature stop-motion animation with handcrafted textures and warm practical lighting",
    "painterly": "Expressive oil-painted cinematic art with rich impasto texture and atmospheric light",
}

CINEMA_AUDIO_MOODS = {
    "natural_ambient": "Natural environmental room tone and organic foley synchronized cleanly to every movement.",
    "cinematic_score": "Rich ambient foley layered beneath a restrained, atmospheric orchestral film score.",
    "intimate_quiet": "Quiet, close-miked room ambience with delicate subtle foley and soft breath of air.",
    "dynamic_action": "Visceral, punchy sound design with kinetic impacts, air rush, and resonant low-end weight.",
    "minimal_foley": "Sparse, crisp diegetic foley anchored strictly to visible physical interactions.",
}


def _resolve_optional_cinema_term(table: Dict[str, str], value: Optional[str]) -> Optional[str]:
    """Resolves a preset key from `table` or preserves custom free-text descriptors."""
    if not value or not str(value).strip():
        return None
    raw = str(value).strip()
    return table.get(raw.lower(), raw)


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
    cam_desc = _resolve_cinema_term(CINEMA_TRAJECTORIES, shot.camera_motion, "static", "camera_motion")
    frame_desc = _resolve_cinema_term(CINEMA_FRAMINGS, shot.shot_scale, "medium_shot", "shot_scale")
    angle_desc = _resolve_cinema_term(
        CINEMA_ANGLES, getattr(shot, "camera_angle", None), "eye_level", "camera_angle"
    )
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

    # Place framing/angle/camera/lighting AFTER style & subject so style tokens stay dominant
    angle_clause = f", {angle_desc}" if getattr(shot, "camera_angle", None) and shot.camera_angle != "eye_level" else ""
    parts.append(f"{frame_desc}{angle_clause}, {cam_desc}, {light_desc}")

    soundscape = (getattr(shot, "soundscape", None) or "").strip().rstrip(".")
    if soundscape:
        parts.append(soundscape)

    if is_continuation:
        parts.append("Maintaining exact visual continuity with the preceding shot")

    return ". ".join(parts) + "."


_SCENE_CHANGE_RE = re.compile(
    r"\b("
    r"backdrop|background|sky|meadows?|forest|jungle|ocean|beach|sea|space|galaxy|stars|"
    r"mountains?|desert|underwater|snow(?:y|ing)?|rain(?:y|ing)?|storm|sunset|sunrise|"
    r"night(?:time)?|indoor|outdoor|castle|palace|volcano|cityscape|street|village|"
    r"wearing|dressed\s+in|transform|replace|relocate|teleport|"
    r"put\s+.+\s+in|place\s+.+\s+in|fly(?:ing)?\s+(?:in|over|above|through)|"
    r"soar(?:ing)?\s+(?:in|over|above|through)|in\s+a\s+|over\s+a\s+|above\s+"
    r")\b",
    flags=re.IGNORECASE,
)


def _is_auto_choice(val: Optional[str]) -> bool:
    return not val or str(val).strip().lower() in ("auto", "none", "default_auto")


def _resolve_remix_mode(requested_mode: str, scene_prompt: str) -> str:
    """Resolves remix_mode='auto' into 'edit_then_animate' for backdrop/setting changes, else 'animate'."""
    mode = (requested_mode or "animate").strip().lower()
    if mode != "auto":
        return mode
    if _SCENE_CHANGE_RE.search(scene_prompt or ""):
        return "edit_then_animate"
    return "animate"


def _resolve_auto_director_model(explicit_model: Optional[str]) -> Optional[str]:
    """Selects an explicit director model, TPM_DIRECTOR_MODEL, or standby VLM/LLM (never scans disk)."""
    for cand in (
        (explicit_model or "").strip(),
        (os.environ.get("TPM_DIRECTOR_MODEL") or "").strip(),
        (os.environ.get("TPM_STANDBY_MODEL") or "").strip(),
    ):
        if not cand:
            continue
        if (
            state.is_image_repo(cand)
            or state.is_video_repo(cand)
            or state.is_3d_repo(cand)
            or state.is_audio_repo(cand)
        ):
            continue
        return cand
    return None


def _infer_auto_cinematography(scene_prompt: str, cinema: CinematographyConfig) -> Dict[str, str]:
    """Infers sensible cinematic defaults for any knob set to 'auto' when falling back deterministically."""
    lower = (scene_prompt or "").lower()
    is_aerial = any(k in lower for k in ("fly", "flying", "soar", "soaring", "sky", "aerial", "meadow", "mountain", "landscape", "clouds"))
    is_portrait = any(k in lower for k in ("portrait", "face", "close-up", "closeup", "eyes", "expression", "whisper", "smile"))
    is_night = any(k in lower for k in ("night", "neon", "cyberpunk", "noir", "rain", "midnight", "alley"))
    is_sunset = any(k in lower for k in ("sunset", "sunrise", "golden", "dusk", "dawn"))
    is_bright_day = any(k in lower for k in ("blue sky", "daylight", "sunny", "clear sky", "meadow", "noon"))

    if not _is_auto_choice(cinema.camera_motion):
        motion = cinema.camera_motion
    elif is_aerial:
        motion = "tracking_shot"
    elif is_portrait:
        motion = "dolly_in"
    else:
        motion = "dolly_in"

    if not _is_auto_choice(cinema.shot_scale):
        scale = cinema.shot_scale
    elif is_aerial:
        scale = "wide_shot"
    elif is_portrait:
        scale = "close_up"
    else:
        scale = "wide_shot"

    if not _is_auto_choice(cinema.camera_angle):
        angle = cinema.camera_angle
    elif is_aerial:
        angle = "low_angle"
    else:
        angle = "eye_level"

    if not _is_auto_choice(cinema.lighting):
        lighting = cinema.lighting
    elif is_night:
        lighting = "cyberpunk_neon" if ("neon" in lower or "cyberpunk" in lower) else "moody_noir"
    elif is_sunset:
        lighting = "golden_hour"
    elif is_bright_day:
        lighting = "cinematic_natural"
    else:
        lighting = "cinematic_natural"

    lens = cinema.lens if not _is_auto_choice(cinema.lens) else ("24mm_wide" if is_aerial else "35mm_anamorphic")
    return {
        "camera_motion": motion,
        "shot_scale": scale,
        "camera_angle": angle,
        "lighting": lighting,
        "lens": lens,
    }


def distill_director_treatment(
    scene_prompt: str,
    cinema: CinematographyConfig,
    parent_shot_context: Optional[Dict[str, Any]] = None,
    *,
    target_model: Optional[str] = None,
    duration_s: Optional[float] = None,
    native_audio: bool = True,
    is_i2v: bool = False,
) -> DirectorTreatment:
    """Synthesizes a clean, model-aware deterministic Director & Cinematographer treatment.

    Unlike legacy tag templates, weaves shot scale, viewpoint angle, lens optics,
    lighting, optional visual style, and (for LTX-2.x) soundscape directly into
    flowing cinematic prose for both Stage 1 (still anchor) and Stage 2 (video).
    """
    from tpm_mlx.engine_video import is_ltx2_model

    clean_scene = (scene_prompt or "").strip().rstrip(".")
    inferred = _infer_auto_cinematography(clean_scene, cinema)
    cam_desc = _resolve_cinema_term(CINEMA_TRAJECTORIES, inferred["camera_motion"], "dolly_in", "camera_motion")
    frame_desc = _resolve_cinema_term(CINEMA_FRAMINGS, inferred["shot_scale"], "wide_shot", "shot_scale")
    lens_desc = _resolve_cinema_term(CINEMA_LENSES, inferred["lens"], "35mm_anamorphic", "lens")
    light_desc = _resolve_cinema_term(CINEMA_LIGHTING, inferred["lighting"], "cinematic_natural", "lighting")
    angle_desc = _resolve_cinema_term(CINEMA_ANGLES, inferred["camera_angle"], "eye_level", "camera_angle")
    speed_key = (cinema.speed or "normal").strip().lower()
    speed_desc = CINEMA_SPEEDS.get(speed_key, CINEMA_SPEEDS["normal"])
    style_desc = _resolve_optional_cinema_term(CINEMA_STYLES, getattr(cinema, "visual_style", None))
    audio_desc = _resolve_optional_cinema_term(CINEMA_AUDIO_MOODS, getattr(cinema, "audio_mood", None))

    is_ltx = is_ltx2_model(target_model) if target_model else False

    # Check continuity with parent shot if present
    continuity_clause = ""
    if parent_shot_context:
        char_desc = parent_shot_context.get("character_desc", "")
        if char_desc:
            continuity_clause = f", maintaining identical character appearance: {char_desc}"

    # 1. Anchor Keyframe Prompt (Stage 1: Still 2D Composition — no motion verbs, no buzzword soup)
    anchor_parts: List[str] = []
    if style_desc:
        anchor_parts.append(f"{style_desc.rstrip('.')}.")
    anchor_parts.append(
        f"A {frame_desc} framed from a {angle_desc}: {clean_scene}{continuity_clause}."
    )
    anchor_parts.append(
        f"Photographed on a {lens_desc} under {light_desc}, with crisp fine texture, natural depth of field, and film-grade color grading."
    )
    anchor_prompt = " ".join(anchor_parts)

    # 2. Kinematic Motion Prompt (Stage 2: Video Physics, Optics, Lighting & Optional Soundscape)
    motion_parts: List[str] = []
    if style_desc:
        motion_parts.append(f"{style_desc.rstrip('.')}.")

    if is_i2v:
        motion_parts.append(
            f"Beginning seamlessly from the reference frame in a single continuous take, {clean_scene}{continuity_clause}."
        )
    else:
        motion_parts.append(f"{clean_scene}{continuity_clause}.")

    motion_parts.append(
        f"Captured as a {frame_desc} from a {angle_desc} with a {cam_desc}, {speed_desc}."
    )
    motion_parts.append(
        f"Illuminated by {light_desc} through a {lens_desc}, with richly detailed textures and cinematic depth."
    )

    soundscape_text: Optional[str] = None
    if is_ltx and native_audio:
        soundscape_text = audio_desc or CINEMA_AUDIO_MOODS["natural_ambient"]
        if not soundscape_text.endswith("."):
            soundscape_text += "."
        motion_parts.append(soundscape_text)
    elif audio_desc:
        soundscape_text = audio_desc

    motion_prompt = " ".join(motion_parts)

    dur_tag = f" (~{duration_s:.1f}s)" if duration_s else ""
    return DirectorTreatment(
        scene_concept=(
            f"Cinematic {inferred['shot_scale']} sequence ({inferred['camera_angle']}) "
            f"with {inferred['camera_motion']} camera dynamics{dur_tag}"
        ),
        anchor_prompt=anchor_prompt,
        motion_prompt=motion_prompt,
        camera_trajectory=cam_desc,
        optical_framing=f"{frame_desc}, {angle_desc}, {lens_desc}",
        lighting_setup=light_desc,
        continuity_notes=f"Linked to shot {parent_shot_context.get('shot_id')}" if parent_shot_context else "Standalone scene",
        soundscape=soundscape_text,
        enhanced_by_llm=False,
        vision_grounded=False,
        director_model=None,
    )


# ---------------------------------------------------------------------------
# LLM / VLM Director & Storyboarder (Memory-Safe, Model-Aware, Vision-Grounded)
# ---------------------------------------------------------------------------

def _normalize_enhance_mode(value: Union[bool, str, None]) -> str:
    if isinstance(value, bool):
        return "always" if value else "never"
    raw = str(value or "auto").strip().lower()
    if raw in ("always", "true", "yes", "on", "1"):
        return "always"
    if raw in ("never", "false", "no", "off", "0"):
        return "never"
    return "auto"


def _strip_reasoning_and_fences(raw_text: str) -> str:
    """Strips <think>...</think> blocks, markdown fences, and surrounding quotes."""
    cleaned = re.sub(r"<think>.*?</think>", "", raw_text or "", flags=re.DOTALL | re.IGNORECASE).strip()
    cleaned = re.sub(r"^```(?:json|text|markdown)?\s*", "", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"\s*```$", "", cleaned)
    return cleaned.strip()


def _format_llm_prompt(llm_eng: Any, system_prompt: str, user_prompt: str) -> str:
    """Applies the text LLM's chat template when available; VLMs handle templating inside generate_stream."""
    backend = getattr(llm_eng, "backend", None)
    if backend in ("vlm", "bonsai2"):
        return f"{system_prompt}\n\n{user_prompt}"

    tok = getattr(llm_eng, "tokenizer", None)
    if tok is not None and hasattr(tok, "apply_chat_template"):
        try:
            messages = [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ]
            return tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        except Exception as exc:
            logger.debug(f"Director LLM apply_chat_template fallback: {exc}")
    return f"{system_prompt}\n\n{user_prompt}\n\nResponse:"


async def _invoke_director_llm(
    *,
    system_prompt: str,
    user_prompt: str,
    image_path: Optional[Path] = None,
    director_model: Optional[str] = None,
    max_tokens: int = 420,
    temperature: float = 0.65,
    evict_after_if_loaded: bool = True,
) -> Tuple[Optional[str], bool, Optional[str]]:
    """Invokes a local LLM/VLM (or optional peer TPM_DIRECTOR_LLM_URL) safely.

    Returns `(raw_output_or_None, used_vision, model_id_used)`.
    Never raises on unavailable LLM — returns `(None, False, None)` so callers
    can fall back gracefully to deterministic cinematography prose.
    """
    llm_eng = getattr(state, "engine", None)
    loaded_temp = False

    # 1. If no local LLM is loaded, auto-select explicit director_model, TPM_DIRECTOR_MODEL, or TPM_STANDBY_MODEL
    target_dir_model = _resolve_auto_director_model(director_model)
    if llm_eng is None and target_dir_model:
        if (
            state.busy_counts.get("video", 0) == 0
            and state.busy_counts.get("image", 0) == 0
            and state.busy_counts.get("3d", 0) == 0
        ):
            try:
                # Evict any idle heavy engines first so temporary 4B VLM never stacks on top
                evicted_idle = False
                if getattr(state, "image_engine", None) is not None:
                    state.unload_image_engine()
                    evicted_idle = True
                if getattr(state, "three_d_engine", None) is not None:
                    state.unload_3d_engine()
                    evicted_idle = True
                if getattr(state, "video_engine", None) is not None:
                    state.unload_video_engine()
                    evicted_idle = True
                if evicted_idle:
                    reclaim_metal_memory()
                logger.info(f"Director Stage 0: loading temporary director model '{target_dir_model}'...")
                kv_size = int(getattr(state, "default_max_kv_size", 16384) or 16384)
                llm_eng = await state.load_engine(target_dir_model, max_kv_size=kv_size)
                loaded_temp = True
            except Exception as exc:
                logger.warning(f"Director Stage 0: failed to load director model '{target_dir_model}': {exc}")
                llm_eng = None

    # 2. Local MLX LLM / VLM path
    if llm_eng is not None and state.busy_counts.get("text", 0) == 0:
        model_id = getattr(llm_eng, "model_id", None) or getattr(state, "active_model_id", None) or director_model or "local-llm"
        is_vlm = getattr(llm_eng, "backend", None) in ("vlm", "bonsai2")
        use_images = [str(image_path)] if (is_vlm and image_path is not None and Path(image_path).is_file()) else None
        prompt_text = _format_llm_prompt(llm_eng, system_prompt, user_prompt)
        loop = asyncio.get_running_loop()

        try:
            def _run_local() -> str:
                with state.active_inference("text"):
                    gen_kwargs: Dict[str, Any] = {
                        "max_tokens": max_tokens,
                        "temperature": temperature,
                        "show_reasoning": False,
                    }
                    if use_images:
                        gen_kwargs["images"] = use_images
                    chunks = list(llm_eng.generate_stream(prompt_text, **gen_kwargs))
                return "".join(
                    c if isinstance(c, str) else str(getattr(c, "text", None) or (c.get("text", "") if isinstance(c, dict) else ""))
                    for c in chunks
                )

            raw = await loop.run_in_executor(state.mlx_executor, _run_local)
            cleaned = _strip_reasoning_and_fences(raw)
            if cleaned:
                return cleaned, bool(use_images), str(model_id)
        except Exception as exc:
            logger.warning(f"Director Stage 0 local LLM synthesis failed (falling back to template): {exc}")
        finally:
            if loaded_temp and evict_after_if_loaded:
                logger.info("Director Stage 0: evicting temporary director LLM and reclaiming Metal memory...")
                state.unload_text_engine()
                reclaim_metal_memory()

    # 3. Optional peer LLM server via TPM_DIRECTOR_LLM_URL (e.g. http://127.0.0.1:2506)
    peer_url = (os.environ.get("TPM_DIRECTOR_LLM_URL") or "").strip().rstrip("/")
    if peer_url:
        endpoint = peer_url if peer_url.endswith("/v1/chat/completions") else f"{peer_url}/v1/chat/completions"
        try:
            import httpx

            user_content: Any = user_prompt
            used_vision = False
            if image_path is not None and Path(image_path).is_file():
                mime_type = mimetypes.guess_type(str(image_path))[0] or "image/png"
                b64 = base64.b64encode(Path(image_path).read_bytes()).decode("ascii")
                user_content = [
                    {"type": "image_url", "image_url": {"url": f"data:{mime_type};base64,{b64}"}},
                    {"type": "text", "text": user_prompt},
                ]
                used_vision = True

            body: Dict[str, Any] = {
                "messages": [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_content},
                ],
                "max_tokens": max_tokens,
                "temperature": temperature,
                "stream": False,
            }
            if director_model:
                body["model"] = director_model

            async with httpx.AsyncClient(timeout=20.0) as client:
                r = await client.post(endpoint, json=body)
                if r.status_code == 200:
                    data = r.json()
                    content = (
                        data.get("choices", [{}])[0]
                        .get("message", {})
                        .get("content", "")
                    )
                    cleaned = _strip_reasoning_and_fences(content)
                    if cleaned:
                        return cleaned, used_vision, str(data.get("model") or peer_url)
        except Exception as exc:
            logger.warning(f"Director Stage 0 peer LLM request failed ({endpoint}): {exc}")

    return None, False, None


def _duration_beat_instruction(duration_s: float) -> str:
    if duration_s <= 3.6:
        return f"Duration is ~{duration_s:.1f}s: choreograph 1 crisp, continuous uninterrupted motion beat."
    if duration_s <= 6.2:
        return f"Duration is ~{duration_s:.1f}s: choreograph 2 smooth chronological beats ('Initially...', 'A moment later...')."
    return (
        f"Duration is ~{duration_s:.1f}s: choreograph 3 evolving chronological beats "
        "(opening action -> mid-clip progression -> natural settling payoff) to avoid repetitive looping."
    )


def _build_director_prompts(
    *,
    scene_prompt: str,
    cinema: CinematographyConfig,
    baseline: DirectorTreatment,
    is_ltx: bool,
    native_audio: bool,
    duration_s: float,
    has_image: bool,
    remix_mode: str,
    needs_anchor_prompt: bool,
    parent_shot_context: Optional[Dict[str, Any]],
) -> Tuple[str, str]:
    """Constructs system & user prompts tailored to LTX-2.5 (audio-visual prose), Wan2.2, and Vision I2V."""
    beat_guide = _duration_beat_instruction(duration_s)
    raw_angle = getattr(cinema, "camera_angle", None)
    angle_desc = (
        ""
        if _is_auto_choice(raw_angle)
        else _resolve_cinema_term(CINEMA_ANGLES, raw_angle, "eye_level", "camera_angle")
    )
    style_desc = _resolve_optional_cinema_term(CINEMA_STYLES, getattr(cinema, "visual_style", None))
    audio_desc = _resolve_optional_cinema_term(CINEMA_AUDIO_MOODS, getattr(cinema, "audio_mood", None))

    if is_ltx:
        if has_image:
            if remix_mode == "edit_then_animate":
                fidelity_rule = (
                    "Keep the subject's identity, anatomy, and design faithful to the reference image, while placing it seamlessly "
                    "into the newly requested environment, pose, lighting, and background. First craft an image-edit instruction for Stage 1, "
                    "then narrate the animated video starting from that edited frame."
                )
            elif remix_mode == "guide":
                fidelity_rule = (
                    "Honor the reference image's composition and subject while smoothly transforming style, atmosphere, or motion as instructed."
                )
            else:
                fidelity_rule = (
                    "Keep the opening frame strictly faithful to the reference image's subject, wardrobe, lighting, setting, and framing; "
                    "narrate a single continuous take starting from this exact frame."
                )
            system_prompt = (
                "You are an expert Film Director and Cinematographer writing a single, highly detailed audio-visual video prompt "
                "for an Image-to-Video model (LTX-2.5).\n"
                f"1. FIRST-FRAME GROUNDING: {fidelity_rule}\n"
                "2. Begin immediately with concrete visual action (never 'The scene opens...' or 'We see...').\n"
                "3. Describe objective, observable details only: materials, clothing, lighting direction, textures, spatial depth, and physical motion.\n"
                "4. Weave the requested shot scale, camera viewpoint angle, camera motion, lens look, and lighting naturally into flowing prose (no tag lists or labels).\n"
                f"5. {beat_guide}\n"
                + (
                    "6. Integrate a natural, believable soundscape (ambient room tone, foley, footsteps, wind, subtle score or quoted dialogue if implied) directly inside the paragraph.\n"
                    if native_audio
                    else "6. Focus strictly on visual motion and atmosphere (no audio descriptions).\n"
                )
                + (
                    "7. Return strict JSON with keys 'scene_concept' (<=15 words), 'anchor_prompt' (concise 40-80 word image-edit instruction preserving the subject from the reference image while placing it in the new setting/pose/lighting), "
                    "'motion_prompt' (140-200 word single continuous chronological audio-visual paragraph animating from that edited frame), and 'soundscape' (1 concise sentence summarizing the audio)."
                    if needs_anchor_prompt
                    else "7. Output ONE rich, continuous paragraph of ~140-200 words. No preamble, no markdown, no bullet points, no labels."
                )
            )
        else:
            system_prompt = (
                "You are an expert Film Director and Cinematographer expanding a user's short idea into a rich, lossless "
                "audio-visual video prompt matching LTX-2.5's training caption style.\n"
                "1. Preserve every element the user requested without contradicting or dropping anything.\n"
                "2. Begin immediately with concrete visual action or detail (never 'The scene opens...', 'We see...', or 'There is...').\n"
                "3. Objective, observable description only: environment materials, textures, lighting direction, colors, wardrobe, posture, spatial depth, and realistic physics.\n"
                "4. Weave shot scale, camera viewpoint angle, camera movement, lens aesthetic, and lighting naturally into flowing prose (never as comma-separated tag lists).\n"
                f"5. {beat_guide}\n"
                + (
                    "6. Integrate a complete, organic soundscape (environmental ambience, foley, subtle score, or quoted speech if implied) naturally inside the same paragraph.\n"
                    if native_audio
                    else "6. Visual direction only — omit audio descriptions.\n"
                )
                + (
                    "7. Return strict JSON with keys 'scene_concept' (<=15 words), 'anchor_prompt' (60-90 word still-frame photograph description with zero motion verbs), "
                    "'motion_prompt' (140-200 word single continuous chronological audio-visual paragraph), and 'soundscape' (1 concise sentence summarizing the audio)."
                    if needs_anchor_prompt
                    else "7. Output ONE rich, continuous paragraph of ~140-200 words. No JSON, no preamble, no bullet points, no labels."
                )
            )
    else:
        # Wan2.2 / Phantom-Wan: style-first concise visual motion prose, no audio cues
        system_prompt = (
            "You are an expert Film Director writing a vivid, style-first visual video prompt for a diffusion video model.\n"
            "1. Place any specified visual style first, then describe the subject, environment, lighting, textures, and clear physical motion.\n"
            "2. Begin immediately with visual detail — avoid meta-phrases like 'The scene opens' or buzzwords like '8k masterpiece'.\n"
            "3. Weave shot scale, camera angle, camera motion, lens look, and lighting naturally into flowing prose.\n"
            f"4. {beat_guide}\n"
            "5. Do NOT include audio or music descriptions.\n"
            + (
                "6. Return strict JSON with keys 'scene_concept' (<=15 words), 'anchor_prompt' (50-80 word still-frame composition prompt), "
                "and 'motion_prompt' (90-140 word single paragraph visual motion prompt)."
                if needs_anchor_prompt
                else "6. Output ONE concise, vivid paragraph of ~90-140 words. No preamble, no markdown, no labels."
            )
        )

    user_lines = [
        f"User scene request: {scene_prompt.strip()}",
        (
            "Shot scale & framing: Choose the most cinematic shot scale that naturally fits the subject, setting, and action."
            if _is_auto_choice(cinema.shot_scale)
            else f"Shot scale: {baseline.optical_framing}"
        ),
        (
            "Camera angle: Choose the most expressive camera viewpoint angle for the subject and motion."
            if _is_auto_choice(getattr(cinema, "camera_angle", None))
            else f"Camera angle: {angle_desc}"
        ),
        (
            "Camera motion: Choose the most natural cinematic camera trajectory for the action (avoid turntable orbit unless appropriate)."
            if _is_auto_choice(cinema.camera_motion)
            else f"Camera motion: {baseline.camera_trajectory}"
        ),
        (
            "Lighting: Choose the most fitting lighting and atmosphere matching the scene request."
            if _is_auto_choice(cinema.lighting)
            else f"Lighting: {baseline.lighting_setup}"
        ),
        f"Pacing: {cinema.speed or 'normal'}",
        f"Target duration: {duration_s:.1f}s",
    ]
    if style_desc:
        user_lines.append(f"Visual style (must be prominent): {style_desc}")
    if is_ltx and native_audio and audio_desc:
        user_lines.append(f"Soundscape / audio mood: {audio_desc}")
    if parent_shot_context and parent_shot_context.get("character_desc"):
        user_lines.append(f"Continuity from prior shot: {parent_shot_context['character_desc']}")
    if has_image:
        user_lines.append(f"Image remix mode: {remix_mode}")

    return system_prompt, "\n".join(user_lines)


def _extract_json_object(text: str) -> Optional[Dict[str, Any]]:
    """Extracts the first JSON object from an LLM response, tolerating surrounding prose."""
    cleaned = _strip_reasoning_and_fences(text)
    if not cleaned:
        return None
    try:
        parsed = json.loads(cleaned)
        if isinstance(parsed, dict):
            return parsed
    except Exception:
        pass
    match = re.search(r"\{.*\}", cleaned, flags=re.DOTALL)
    if match:
        try:
            parsed = json.loads(match.group(0))
            if isinstance(parsed, dict):
                return parsed
        except Exception:
            pass
    return None


async def synthesize_director_treatment(
    req: SceneDirectorRequest,
    parent_shot_context: Optional[Dict[str, Any]] = None,
    resolved_image_path: Optional[Path] = None,
    *,
    evict_temp_llm: bool = True,
) -> DirectorTreatment:
    """Async AI Director Stage 0: upgrades deterministic baseline via local LLM/VLM when enabled & available.

    Supports:
      - User pre-edited overrides (`custom_motion_prompt` / `custom_anchor_prompt`)
      - Vision-grounded I2V remix direction when `resolved_image_path` is provided and a VLM is loaded
      - Model-aware LTX-2.5 audio-visual prose vs. Wan2.2 style-first visual prose
      - Graceful fallback to the upgraded deterministic `distill_director_treatment()`
    """
    from tpm_mlx.engine_video import is_ltx2_model

    cinema = req.cinematography or CinematographyConfig()
    is_ltx = is_ltx2_model(req.video_model)
    duration_s = float(req.num_frames) / max(int(req.fps or 16), 1)
    has_image = resolved_image_path is not None or bool(req.anchor_image_url)

    baseline = distill_director_treatment(
        req.scene_prompt,
        cinema,
        parent_shot_context,
        target_model=req.video_model,
        duration_s=duration_s,
        native_audio=bool(getattr(req, "native_audio", True)),
        is_i2v=has_image,
    )

    # Respect pre-edited custom prompts from /v1/video/director/plan
    custom_motion = (getattr(req, "custom_motion_prompt", None) or "").strip()
    custom_anchor = (getattr(req, "custom_anchor_prompt", None) or "").strip()
    if custom_motion or custom_anchor:
        if custom_motion:
            baseline.motion_prompt = custom_motion
        if custom_anchor:
            baseline.anchor_prompt = custom_anchor
        return baseline

    mode = _normalize_enhance_mode(getattr(req, "enhance_prompt", "auto"))
    if mode == "never":
        return baseline

    word_count = len((req.scene_prompt or "").split())
    # In 'auto' mode, don't overwrite already-detailed manual scripts (>85 words) unless grounding an image
    if mode == "auto" and word_count >= 85 and resolved_image_path is None:
        logger.info(f"Director Stage 0: prompt already detailed ({word_count} words); preserving user prose.")
        return baseline

    effective_remix_mode = _resolve_remix_mode(
        (getattr(req, "remix_mode", "animate") or "animate").strip().lower(),
        req.scene_prompt,
    )
    needs_anchor = (
        (not getattr(req, "skip_anchor", False)) and (not has_image)
    ) or (has_image and effective_remix_mode == "edit_then_animate")
    system_prompt, user_prompt = _build_director_prompts(
        scene_prompt=req.scene_prompt,
        cinema=cinema,
        baseline=baseline,
        is_ltx=is_ltx,
        native_audio=bool(getattr(req, "native_audio", True)),
        duration_s=duration_s,
        has_image=has_image,
        remix_mode=effective_remix_mode,
        needs_anchor_prompt=needs_anchor,
        parent_shot_context=parent_shot_context,
    )

    raw_text, used_vision, model_used = await _invoke_director_llm(
        system_prompt=system_prompt,
        user_prompt=user_prompt,
        image_path=resolved_image_path,
        director_model=getattr(req, "director_model", None),
        max_tokens=520 if needs_anchor else 380,
        temperature=0.65,
        evict_after_if_loaded=evict_temp_llm,
    )
    if not raw_text:
        return baseline

    def _apply_auto_labels(tr: DirectorTreatment) -> None:
        if _is_auto_choice(cinema.camera_motion):
            tr.camera_trajectory = "Auto (AI Director's Choice)"
        if _is_auto_choice(cinema.shot_scale) or _is_auto_choice(getattr(cinema, "camera_angle", None)):
            tr.optical_framing = "Auto (AI Director's Choice)"
        if _is_auto_choice(cinema.lighting):
            tr.lighting_setup = "Auto (AI Director's Choice)"

    if needs_anchor:
        parsed = _extract_json_object(raw_text)
        if parsed and isinstance(parsed.get("motion_prompt"), str) and parsed["motion_prompt"].strip():
            baseline.motion_prompt = parsed["motion_prompt"].strip()
            if isinstance(parsed.get("anchor_prompt"), str) and parsed["anchor_prompt"].strip():
                baseline.anchor_prompt = parsed["anchor_prompt"].strip()
            if isinstance(parsed.get("scene_concept"), str) and parsed["scene_concept"].strip():
                baseline.scene_concept = parsed["scene_concept"].strip()
            else:
                baseline.scene_concept = f"AI Directed: {req.scene_prompt.strip()[:96]}"
            if isinstance(parsed.get("soundscape"), str) and parsed["soundscape"].strip():
                baseline.soundscape = parsed["soundscape"].strip()
            _apply_auto_labels(baseline)
            baseline.enhanced_by_llm = True
            baseline.vision_grounded = used_vision
            baseline.director_model = model_used
            return baseline

    # Clean single-paragraph motion prompt output
    paragraph = " ".join(line.strip() for line in raw_text.splitlines() if line.strip()).strip('"\'“”')
    if len(paragraph.split()) >= 12:
        baseline.motion_prompt = paragraph
        baseline.scene_concept = f"AI Directed: {req.scene_prompt.strip()[:96]}"
        _apply_auto_labels(baseline)
        baseline.enhanced_by_llm = True
        baseline.vision_grounded = used_vision
        baseline.director_model = model_used
        logger.info(
            f"Director Stage 0 enhanced prompt via '{model_used}' "
            f"(vision_grounded={used_vision}, words={len(paragraph.split())})."
        )
    return baseline


def _build_deterministic_storyboard(req: StoryboardRequest) -> StoryboardResponse:
    """Deterministic multi-shot cinematographic arc fallback (Establishing -> Action -> Payoff)."""
    n = max(2, min(6, int(req.num_shots)))
    per_shot_dur = max(1.0, min(10.0, round(float(req.total_duration_s) / n, 1)))
    concept = req.narrative_concept.strip().rstrip(".")
    audio_hint = _resolve_optional_cinema_term(CINEMA_AUDIO_MOODS, req.audio_mood)

    arc_templates = [
        ("wide_shot", "eye_level", "dolly_in", "cinematic_natural", "crossfade", False,
         f"Establishing view introducing the world and central subject of {concept}"),
        ("medium_shot", "front_facing", "tracking_shot", "cinematic_natural", "cut", True,
         f"Dynamic central action developing {concept} with heightened momentum and expressive movement"),
        ("close_up", "low_angle", "dolly_in", "golden_hour", "fade", True,
         f"Intimate emotional payoff and intricate detail culminating {concept}"),
        ("wide_shot", "high_angle", "dolly_out", "golden_hour", "crossfade", True,
         f"Lingering pull-back revealing the aftermath and environmental scale of {concept}"),
        ("medium_shot", "over_the_shoulder", "pan_right", "volumetric_god_rays", "cut", True,
         f"Transitional perspective deepening the spatial atmosphere of {concept}"),
        ("extreme_close_up", "eye_level", "static", "cinematic_natural", "fade", True,
         f"Final micro-detail resonance closing {concept}"),
    ]

    shots: List[ChainedShot] = []
    for idx in range(n):
        if idx == 0:
            tpl = arc_templates[0]
        elif idx == n - 1:
            tpl = arc_templates[2] if n <= 3 else arc_templates[3]
        else:
            tpl = arc_templates[1 if idx % 2 == 1 else min(idx + 2, len(arc_templates) - 1)]

        scale, angle, motion, light, trans, cont, prompt_txt = tpl
        shots.append(
            ChainedShot(
                prompt=prompt_txt,
                shot_scale=scale,
                camera_angle=angle,
                camera_motion=motion,
                lighting=light,
                soundscape=audio_hint,
                duration_s=per_shot_dur,
                transition_to_next=trans if idx < n - 1 else "cut",
                continuity_with_previous=cont if idx > 0 else False,
            )
        )

    return StoryboardResponse(
        narrative_concept=req.narrative_concept,
        style_prefix=req.style_prefix,
        characters=dict(req.characters or {}),
        shots=shots,
        total_duration_s=round(sum(s.duration_s for s in shots), 2),
        enhanced_by_llm=False,
        director_model=None,
    )


async def generate_storyboard(
    req: StoryboardRequest,
    *,
    evict_temp_llm: bool = True,
) -> StoryboardResponse:
    """Decomposes a single story concept into a coherent multi-shot cinematic storyboard."""
    fallback = _build_deterministic_storyboard(req)
    mode = _normalize_enhance_mode(req.enhance_prompt)
    if mode == "never":
        return fallback

    valid_scales = sorted(CINEMA_FRAMINGS.keys())
    valid_angles = sorted(CINEMA_ANGLES.keys())
    valid_motions = sorted(CINEMA_TRAJECTORIES.keys())
    valid_lights = sorted(CINEMA_LIGHTING.keys())
    valid_transitions = ["cut", "crossfade", "whip_pan", "fade", "dissolve"]

    system_prompt = (
        "You are an acclaimed Film Director and Storyboard Artist. Break the user's narrative concept into a cohesive "
        f"{req.num_shots}-shot cinematic sequence totaling ~{req.total_duration_s:.1f} seconds.\n"
        "Vary shot scale and camera movement purposefully across the narrative arc (e.g. establishing wide -> medium action -> close-up payoff).\n"
        "Return ONLY valid JSON with this exact schema:\n"
        "{\n"
        '  "style_prefix": "shared visual aesthetic across all shots",\n'
        '  "characters": {"CharacterName": "consistent visual appearance"},\n'
        '  "shots": [\n'
        "    {\n"
        '      "prompt": "vivid 40-80 word observable shot description with clear physical motion",\n'
        f'      "shot_scale": one of {valid_scales},\n'
        f'      "camera_angle": one of {valid_angles},\n'
        f'      "camera_motion": one of {valid_motions},\n'
        f'      "lighting": one of {valid_lights},\n'
        '      "soundscape": "1 concise sentence describing ambient sound and foley for this shot",\n'
        '      "duration_s": float between 2.0 and 8.0,\n'
        f'      "transition_to_next": one of {valid_transitions},\n'
        '      "continuity_with_previous": boolean\n'
        "    }\n"
        "  ]\n"
        "}\n"
        "No markdown, no commentary — JSON only."
    )

    user_lines = [
        f"Narrative concept: {req.narrative_concept.strip()}",
        f"Number of shots: {req.num_shots}",
        f"Total duration target: {req.total_duration_s:.1f}s",
    ]
    if req.style_prefix:
        user_lines.append(f"Required visual style: {req.style_prefix}")
    if req.characters:
        user_lines.append(f"Required characters: {json.dumps(req.characters)}")
    if req.audio_mood:
        user_lines.append(f"Audio mood: {req.audio_mood}")

    raw_text, _, model_used = await _invoke_director_llm(
        system_prompt=system_prompt,
        user_prompt="\n".join(user_lines),
        director_model=req.director_model,
        max_tokens=900,
        temperature=0.7,
        evict_after_if_loaded=evict_temp_llm,
    )
    if not raw_text:
        return fallback

    parsed = _extract_json_object(raw_text)
    if not parsed or not isinstance(parsed.get("shots"), list) or len(parsed["shots"]) < 2:
        logger.warning("Director Storyboarder: LLM returned invalid JSON shot list; using deterministic arc.")
        return fallback

    cleaned_shots: List[ChainedShot] = []
    default_dur = max(1.0, min(10.0, round(float(req.total_duration_s) / max(len(parsed["shots"]), 1), 1)))
    for idx, item in enumerate(parsed["shots"][: max(2, min(6, req.num_shots))]):
        if not isinstance(item, dict):
            continue
        p_txt = str(item.get("prompt") or "").strip()
        if not p_txt:
            continue
        scale = str(item.get("shot_scale") or "medium_shot").strip().lower()
        if scale not in CINEMA_FRAMINGS:
            scale = "medium_shot"
        angle = str(item.get("camera_angle") or "eye_level").strip().lower()
        if angle not in CINEMA_ANGLES:
            angle = "eye_level"
        motion = str(item.get("camera_motion") or "static").strip().lower()
        if motion not in CINEMA_TRAJECTORIES:
            motion = "static"
        light = str(item.get("lighting") or "cinematic_natural").strip().lower()
        if light not in CINEMA_LIGHTING:
            light = "cinematic_natural"
        trans = str(item.get("transition_to_next") or "cut").strip().lower()
        if trans not in TRANSITION_MAP:
            trans = "cut"
        try:
            dur = max(1.0, min(10.0, float(item.get("duration_s") or default_dur)))
        except (TypeError, ValueError):
            dur = default_dur
        sound = str(item.get("soundscape") or "").strip() or None
        cont = bool(item.get("continuity_with_previous", idx > 0)) if idx > 0 else False

        cleaned_shots.append(
            ChainedShot(
                prompt=p_txt,
                shot_scale=scale,
                camera_angle=angle,
                camera_motion=motion,
                lighting=light,
                soundscape=sound,
                duration_s=round(dur, 1),
                transition_to_next=trans,
                continuity_with_previous=cont,
            )
        )

    if len(cleaned_shots) < 2:
        return fallback

    style_out = req.style_prefix or (
        str(parsed.get("style_prefix")).strip() if parsed.get("style_prefix") else None
    )
    chars_out: Dict[str, str] = {}
    if isinstance(parsed.get("characters"), dict):
        for k, v in parsed["characters"].items():
            if str(k).strip() and str(v).strip():
                chars_out[str(k).strip()] = str(v).strip()
    if req.characters:
        chars_out.update(req.characters)

    return StoryboardResponse(
        narrative_concept=req.narrative_concept,
        style_prefix=style_out,
        characters=chars_out,
        shots=cleaned_shots,
        total_duration_s=round(sum(s.duration_s for s in cleaned_shots), 2),
        enhanced_by_llm=True,
        director_model=model_used,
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

        from tpm_mlx.diffusion_video.image_io import (
            compute_auto_aspect_size,
            resolve_input_image_path,
        )
        from tpm_mlx.engine_video import is_ltx2_model

        is_ltx = is_ltx2_model(req.video_model)
        requested_remix_mode = (getattr(req, "remix_mode", "animate") or "animate").strip().lower()
        remix_mode = _resolve_remix_mode(requested_remix_mode, req.scene_prompt)
        if requested_remix_mode == "auto":
            logger.info(f"Smart Remix auto-selected '{remix_mode}' for prompt: '{req.scene_prompt[:80]}'")
        eff_w, eff_h = req.width, req.height
        eff_binding = "auto"
        eff_strength = 1.0

        # Resolve user-supplied anchor image early so Stage 0 VLM can inspect Frame 0 directly
        resolved_src: Optional[Path] = None
        public_src_url: Optional[str] = None
        if req.anchor_image_url:
            resolved_src, public_src_url = resolve_input_image_path(str(req.anchor_image_url))

        # Stage 0: AI Director Treatment (LLM/VLM enhanced when available, deterministic fallback otherwise)
        logger.info(f"AI Director analyzing scene intent for shot '{shot_id}'...")
        treatment = await synthesize_director_treatment(
            req,
            parent_shot_context=parent_ctx,
            resolved_image_path=resolved_src,
            evict_temp_llm=True,
        )

        resp = SceneDirectorResponse(
            created=int(time.time()),
            task_id=shot_id,
            model=req.video_model,
            status="processing",
            stage="anchor_generation",
            director_treatment=treatment,
            anchor_image_url=public_src_url or req.anchor_image_url,
            progress=0.1,
        )
        self.active_tasks[shot_id] = resp
        if progress_cb:
            dir_note = (
                "Director VLM Analysis Complete"
                if treatment.vision_grounded
                else ("Director LLM Analysis Complete" if treatment.enhanced_by_llm else "Director Analysis Complete")
            )
            progress_cb(0.1, dir_note)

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

        # Stage 1: Anchor Keyframe Generation / Image Remix
        if self.is_cancelled(shot_id):
            self._clear_cancel(shot_id)
            resp.status = "cancelled"
            resp.stage = "cancelled"
            return resp
        anchor_image_path = None
        if getattr(req, "skip_anchor", False) and not req.anchor_image_url:
            logger.info("skip_anchor=True: Bypassing Stage 1 anchor keyframing for direct T2V synthesis.")
            resp.progress = 0.4
        elif resolved_src is not None:
            if bool(getattr(req, "auto_aspect", True)):
                new_w, new_h = compute_auto_aspect_size(
                    resolved_src, eff_w, eff_h, divisor=64 if is_ltx else 32
                )
                if (new_w, new_h) != (eff_w, eff_h):
                    logger.info(f"auto_aspect: adjusted scene size {eff_w}x{eff_h} -> {new_w}x{new_h} from anchor image.")
                    eff_w, eff_h = new_w, new_h

            if remix_mode == "edit_then_animate":
                resp.stage = "anchor_edit"
                logger.info(f"Executing Stage 1 (Image Edit Remix) using {req.anchor_model}...")
                if progress_cb:
                    progress_cb(0.2, f"Remixing Anchor Image ({req.anchor_model})")

                img_engine = await state.get_or_load_image_engine(req.anchor_model)
                if not getattr(img_engine, "supports_editing", False):
                    raise ValueError(
                        f"Anchor model '{req.anchor_model}' does not support instruction-based image editing. "
                        "Use 'OsaurusAI/Qwen-Image-2.1-Turbo-mflux-4bit' or 'mlx-community/FLUX.2-klein-9B'."
                    )
                edit_instruction = (
                    getattr(req, "edit_prompt", None)
                    or (treatment.anchor_prompt if treatment.enhanced_by_llm else None)
                    or req.scene_prompt
                ).strip()

                def _run_anchor_edit():
                    with state.active_inference("image"):
                        out_name = f"remix_anchor_{shot_id}.png"
                        out_path = state.images_dir / out_name
                        state.images_dir.mkdir(parents=True, exist_ok=True)
                        img_engine.edit(
                            image_paths=[str(resolved_src)],
                            prompt=edit_instruction,
                            size=f"{eff_w}x{eff_h}",
                            seed=req.seed,
                            output_path=out_path,
                        )
                        return out_path

                anchor_image_path = await loop.run_in_executor(state.mlx_executor, _run_anchor_edit)
                resp.anchor_image_url = f"/images/{anchor_image_path.name}"
                resp.progress = 0.4
                eff_binding = "replace"
                eff_strength = float(req.image_strength) if req.image_strength is not None else 1.0
                logger.info(
                    f"Stage 1 remixed anchor saved at {anchor_image_path} ({get_active_memory_gb():.2f} GB RAM)."
                )

                # Memory Gate: Evict Image Engine & Reclaim Metal Unified Memory
                logger.info("Engaging Memory Gate: Evicting Image Engine to clear RAM before video diffusion...")
                state.unload_image_engine()
                reclaim_metal_memory()
                logger.info(f"Memory Gate cleared: Active memory at {get_active_memory_gb():.2f} GB RAM.")
            elif remix_mode == "guide":
                logger.info(f"Using user-supplied anchor image with LTX guidance remix: {resolved_src}")
                anchor_image_path = resolved_src
                resp.anchor_image_url = public_src_url
                resp.progress = 0.4
                eff_binding = "guide"
                eff_strength = float(req.image_strength) if req.image_strength is not None else 0.75
            else:
                # Default: "animate" (fastest, keeps original frame 0 untouched)
                logger.info(f"Using user-supplied anchor image for direct animation: {resolved_src}")
                anchor_image_path = resolved_src
                resp.anchor_image_url = public_src_url
                resp.progress = 0.4
                eff_binding = "replace"
                eff_strength = float(req.image_strength) if req.image_strength is not None else 1.0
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
                        size=f"{eff_w}x{eff_h}",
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

        ltx_native_audio = bool(is_ltx and getattr(req, "native_audio", True))

        def _run_video():
            with state.active_inference("video"):
                vid_req = VideoGenerationRequest(
                    model=req.video_model,
                    prompt=treatment.motion_prompt,
                    image_url=str(anchor_image_path) if anchor_image_path else None,
                    image_strength=eff_strength,
                    image_binding=eff_binding,
                    auto_aspect=False,
                    num_frames=target_num_frames,
                    fps=req.fps,
                    width=eff_w,
                    height=eff_h,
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
        vid_metrics = getattr(vid_response, "tpm_metrics", None)
        peak_mem = max(
            float(getattr(vid_metrics, "peak_memory_gb", 0.0) or 0.0),
            float(get_active_memory_gb() or 0.0),
        )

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
            resolution=getattr(vid_metrics, "resolution", None) or f"{eff_w}x{eff_h}",
            model=req.video_model,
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

        effective_shots = list(req.shots or [])
        effective_style = getattr(req, "style_prefix", None)
        effective_chars = dict(getattr(req, "characters", None) or {})

        if not effective_shots and getattr(req, "auto_storyboard", False):
            if progress_cb:
                progress_cb(0.02, "Drafting Multi-Shot Storyboard...")
            sb = await generate_storyboard(
                StoryboardRequest(
                    narrative_concept=req.narrative_concept,
                    num_shots=getattr(req, "num_shots", 3),
                    total_duration_s=getattr(req, "total_duration_s", 15.0),
                    style_prefix=effective_style,
                    characters=effective_chars or None,
                    model=req.model,
                    enhance_prompt=getattr(req, "enhance_prompt", "auto"),
                    director_model=getattr(req, "director_model", None),
                ),
                evict_temp_llm=True,
            )
            effective_shots = sb.shots
            if not effective_style and sb.style_prefix:
                effective_style = sb.style_prefix
            if sb.characters:
                merged_chars = dict(sb.characters)
                merged_chars.update(effective_chars)
                effective_chars = merged_chars

        total_shots = len(effective_shots)
        logger.info(f"Executing AI Director Chained Sequence '{chain_id}' ({total_shots} shots, concept='{req.narrative_concept}')...")

        loop = asyncio.get_running_loop()

        # Optional master Audio-First Stage (timing="before")
        master_audio_cfg = getattr(req, "audio_config", None)
        if master_audio_cfg and not master_audio_cfg.scene_context:
            master_audio_cfg.scene_context = req.narrative_concept + ". " + " | ".join(s.prompt for s in effective_shots)
        pre_master_audio: Optional[Path] = None
        master_audio_url: Optional[str] = None
        if master_audio_cfg and master_audio_cfg.enabled and master_audio_cfg.timing == "before":
            logger.info(f"Chained Audio-First Stage (before video): mode='{master_audio_cfg.mode}'...")
            total_planned_dur = sum(s.duration_s for s in effective_shots)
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

        for idx, shot in enumerate(effective_shots):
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
                style_prefix=effective_style,
                characters=effective_chars or None,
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
        transitions = [s.transition_to_next for s in effective_shots[:-1]]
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

