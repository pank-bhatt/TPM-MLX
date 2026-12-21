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
    """Probes the precise duration of a video file using ffprobe."""
    cmd = [
        "ffprobe", "-v", "error", "-show_entries", "format=duration",
        "-of", "default=noprint_wrappers=1:nokey=1", str(video_path)
    ]
    res = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, check=True)
    return float(res.stdout.strip())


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

    async def execute_scene(
        self,
        req: SceneDirectorRequest,
        task_id: Optional[str] = None,
        progress_cb: Optional[Callable[[float, str], None]] = None,
    ) -> SceneDirectorResponse:
        """Executes the full two-stage generation pipeline."""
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

        # Stage 1: Anchor Keyframe Generation
        anchor_image_path = None
        if req.anchor_image_url:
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
        resp.stage = "video_generation"
        if progress_cb:
            progress_cb(0.5, f"Synthesizing Kinematic Video ({req.video_model})")
        logger.info(f"Executing Stage 2 (Video Animation) using {req.video_model}...")

        vid_engine = await state.get_or_load_video_engine(req.video_model)

        def _run_video():
            with state.active_inference("video"):
                vid_req = VideoGenerationRequest(
                    model=req.video_model,
                    prompt=treatment.motion_prompt,
                    image_url=str(anchor_image_path),
                    num_frames=req.num_frames,
                    fps=req.fps,
                    width=req.width,
                    height=req.height,
                    steps=req.steps or 25,
                    seed=req.seed,
                )
                vid_res = vid_engine.generate(vid_req, task_id=shot_id)
                return vid_res

        vid_response = await loop.run_in_executor(state.mlx_executor, _run_video)

        # Stage 3: Completion & Telemetry
        elapsed = time.perf_counter() - t_start
        fps_gen = req.num_frames / max(elapsed, 0.001)
        peak_mem = get_active_memory_gb()

        video_url = vid_response.data[0].video_url if vid_response.data else None
        metrics = VideoMetrics(
            generation_time_s=round(elapsed, 2),
            fps_generated=round(fps_gen, 2),
            total_frames=req.num_frames,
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
        """Executes a multi-shot chained cinematic sequence with sequential memory barriers."""
        chain_id = task_id or f"chain_{int(time.time())}_{uuid.uuid4().hex[:8]}"
        t_start = time.perf_counter()
        total_shots = len(req.shots)
        logger.info(f"Executing AI Director Chained Sequence '{chain_id}' ({total_shots} shots, concept='{req.narrative_concept}')...")

        loop = asyncio.get_running_loop()
        vid_engine = await state.get_or_load_video_engine(req.model)

        shot_results: List[ChainedShotResult] = []
        previous_tail_image_path: Optional[Path] = None
        max_peak_mem_gb = 0.0

        for idx, shot in enumerate(req.shots):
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
            master_video_url=f"/videos/{master_name}",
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

