# Copyright © 2026 TPM-MLX Authors. All rights reserved.

import os
import gc
import sys
import logging
from pathlib import Path
from typing import List, Dict, Any, Union, Optional
from huggingface_hub import scan_cache_dir


class SafeStream:
    """Wraps a stream to silently ignore BrokenPipeError and related OSErrors (e.g. when pipes close on background tasks)."""
    def __init__(self, target):
        self._target = target

    def write(self, s):
        try:
            return self._target.write(s)
        except (BrokenPipeError, OSError):
            return len(s) if hasattr(s, "__len__") else 0

    def flush(self):
        try:
            return self._target.flush()
        except (BrokenPipeError, OSError):
            pass

    def isatty(self):
        try:
            return self._target.isatty()
        except Exception:
            return False

    def fileno(self):
        try:
            return self._target.fileno()
        except Exception:
            raise OSError("SafeStream has no fileno")

    def __getattr__(self, attr):
        return getattr(self._target, attr)


def install_safe_streams():
    """Protects sys.stdout and sys.stderr against BrokenPipeError."""
    if not isinstance(sys.stdout, SafeStream):
        sys.stdout = SafeStream(sys.stdout)
    if not isinstance(sys.stderr, SafeStream):
        sys.stderr = SafeStream(sys.stderr)


# Automatically protect streams
install_safe_streams()

# Set up logging format
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S"
)
logger = logging.getLogger("tpm-mlx")


def get_logger(name: str) -> logging.Logger:
    """Returns a logger with the configured prefix."""
    return logging.getLogger(f"tpm-mlx.{name}")


def set_process_title(title: str) -> None:
    """Sets the OS process title and pthread name so ps, top, and Activity Monitor show it."""
    try:
        import setproctitle
        setproctitle.setproctitle(title)
    except Exception:
        pass

    try:
        import ctypes
        import ctypes.util
        lib = ctypes.CDLL(ctypes.util.find_library("c"))
        name_bytes = title[:63].encode("utf-8")
        lib.pthread_setname_np(name_bytes)
    except Exception:
        pass


def update_process_title(
    port: Optional[Union[int, str]] = None,
    extra: Optional[str] = None,
    models: Optional[List[str]] = None,
) -> str:
    """Computes and updates the process title with port and loaded model descriptors.

    Format: tpm-mlx:{port} [{model_descriptors}]
    Example: tpm-mlx:2505 [vid:Wan2.2-T2V-A14B-MLX]
    """
    p = port or os.environ.get("TPM_PORT", "2505")
    if models is None:
        try:
            from tpm_mlx import state
            active_models = []
            seen = set()

            def _add_model(prefix: str, model_id: Optional[str]) -> None:
                if not model_id:
                    return
                m_name = str(model_id).split("/")[-1]
                key = f"{prefix}:{m_name}"
                if key not in seen:
                    seen.add(key)
                    active_models.append(key)

            loaded_id = getattr(state, "loaded_model_id", None)
            if loaded_id:
                if hasattr(state, "is_video_repo") and state.is_video_repo(loaded_id):
                    _add_model("vid", loaded_id)
                elif hasattr(state, "is_3d_repo") and state.is_3d_repo(loaded_id):
                    _add_model("3d", loaded_id)
                elif hasattr(state, "is_image_repo") and state.is_image_repo(loaded_id):
                    _add_model("img", loaded_id)
                else:
                    _add_model("llm", loaded_id)

            if getattr(state, "image_engine", None):
                img_id = getattr(state, "loaded_image_model_id", None) or getattr(state.image_engine, "model_id", None) or getattr(state.image_engine, "model_name", None) or "loaded"
                _add_model("img", img_id)
            if getattr(state, "video_engine", None):
                vid_id = getattr(state, "loaded_video_model_id", None) or getattr(state.video_engine, "model_id", None) or "loaded"
                _add_model("vid", vid_id)
            if getattr(state, "three_d_engine", None):
                td_id = getattr(state, "loaded_3d_model_id", None) or getattr(state.three_d_engine, "model_id", None) or getattr(state.three_d_engine, "model_name", None) or "loaded"
                _add_model("3d", td_id)
            if getattr(state, "stt_engine", None) and getattr(state, "loaded_stt_model_id", None):
                _add_model("stt", state.loaded_stt_model_id)
            if getattr(state, "tts_engine", None) and getattr(state, "loaded_tts_model_id", None):
                _add_model("tts", state.loaded_tts_model_id)
        except Exception:
            active_models = []
    else:
        active_models = models

    status_str = ", ".join(active_models) if active_models else "idle"
    if extra:
        status_str = f"{status_str} ({extra})"

    title = f"tpm-mlx:{p} [{status_str}]"
    set_process_title(title)
    return title



def get_active_memory_gb() -> float:
    """
    Returns the current active Unified Memory allocated by MLX in gigabytes.
    Unlike get_peak_memory(), this reflects actual live tensors (model weights + KV cache)
    and drops back down when models or caches are freed.
    """
    import mlx.core as mx
    if hasattr(mx, "get_active_memory"):
        return mx.get_active_memory() / 1e9
    return mx.get_peak_memory() / 1e9


def get_total_memory_gb() -> Optional[float]:
    """Returns total physical Unified Memory in gigabytes."""
    try:
        pages = os.sysconf("SC_PHYS_PAGES")
        page_size = os.sysconf("SC_PAGE_SIZE")
        if pages > 0 and page_size > 0:
            return (pages * page_size) / (1024 ** 3)
    except Exception:
        pass
    return None


def get_process_rss_gb() -> float:
    """Returns current process Resident Set Size (RSS) in gigabytes."""
    try:
        import subprocess
        out = subprocess.check_output(
            ["ps", "-o", "rss=", "-p", str(os.getpid())],
            text=True,
            timeout=1.5,
        ).strip()
        if out:
            return int(out) / (1024 ** 2)
    except Exception:
        pass
    try:
        import resource
        rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        # macOS reports ru_maxrss in bytes; Linux reports KiB
        return (rss / (1024 ** 3)) if sys.platform == "darwin" else (rss / (1024 ** 2))
    except Exception:
        return 0.0


def get_available_memory_gb() -> Optional[float]:
    """Estimates currently reclaimable/free physical RAM on macOS via vm_stat (GB)."""
    if sys.platform != "darwin":
        return None
    try:
        import re
        import subprocess
        out = subprocess.check_output(["vm_stat"], text=True, timeout=1.5)
        m_page = re.search(r"page size of (\d+) bytes", out)
        page_size = int(m_page.group(1)) if m_page else 16384
        reclaimable_keys = (
            "Pages free",
            "Pages inactive",
            "Pages speculative",
            "Pages purgeable",
        )
        total_pages = 0
        for key in reclaimable_keys:
            m = re.search(rf"{re.escape(key)}:\s+(\d+)\.", out)
            if m:
                total_pages += int(m.group(1))
        if total_pages > 0:
            return (total_pages * page_size) / (1024 ** 3)
    except Exception:
        pass
    return None


def estimate_required_memory_gb(modality: str, model_id: Optional[str] = None) -> float:
    """Conservative active RAM estimate (GB) used by the pre-load admission check."""
    lower = (model_id or "").lower()
    if modality == "video":
        if "wan2.2" in lower or "wan22" in lower or "a14b" in lower:
            return 28.0
        if "ltx" in lower:
            if any(tag in lower for tag in ("2.5", "2.3", "q4", "distilled")):
                return 18.0
            return 28.0
        return 10.0
    if modality == "3d":
        if "flito" in lower:
            return 8.0
        return 16.0
    if modality == "image":
        if "9b" in lower or "qwen-image" in lower:
            return 14.0
        return 10.0
    if modality == "text":
        if any(k in lower for k in ("70b", "72b", "65b")):
            return 42.0
        if any(k in lower for k in ("35b", "32b", "30b", "27b", "26b")):
            return 20.0
        if any(k in lower for k in ("14b", "13b", "12b")):
            return 10.0
        return 5.0
    return 4.0


def configure_metal_memory(
    cache_limit_gb: Optional[float] = None,
    memory_limit_gb: Optional[float] = None,
) -> None:
    """Configures MLX Metal allocator cache limit AND active memory ceiling.

    Cache limit defaults to 4.0 GB (TPM_MLX_METAL_CACHE_LIMIT_GB).
    Active memory limit defaults to 80% of physical RAM (TPM_MLX_MEMORY_LIMIT_GB)
    so a runaway allocation raises an exception instead of triggering a macOS Jetsam storm.
    """
    import mlx.core as mx
    env_cache = os.environ.get("TPM_MLX_METAL_CACHE_LIMIT_GB")
    target_cache_gb = float(env_cache) if env_cache is not None else (cache_limit_gb if cache_limit_gb is not None else 4.0)
    if target_cache_gb > 0:
        try:
            limit_bytes = int(target_cache_gb * 1024 * 1024 * 1024)
            if hasattr(mx, "set_cache_limit"):
                mx.set_cache_limit(limit_bytes)
            elif hasattr(mx, "metal") and hasattr(mx.metal, "set_cache_limit"):
                mx.metal.set_cache_limit(limit_bytes)
            logger.info(f"Configured MLX Metal cache limit to {target_cache_gb:.1f} GB")
        except Exception as e:
            logger.debug(f"Could not configure MLX Metal cache limit: {e}")

    env_mem = os.environ.get("TPM_MLX_MEMORY_LIMIT_GB")
    if env_mem is not None:
        target_mem_gb: Optional[float] = float(env_mem)
    elif memory_limit_gb is not None:
        target_mem_gb = memory_limit_gb
    else:
        total_gb = get_total_memory_gb()
        target_mem_gb = round(total_gb * 0.80, 1) if total_gb else None

    if target_mem_gb and target_mem_gb > 0:
        try:
            mem_bytes = int(target_mem_gb * 1024 * 1024 * 1024)
            if hasattr(mx, "set_memory_limit"):
                mx.set_memory_limit(mem_bytes)
                logger.info(f"Configured MLX active memory limit to {target_mem_gb:.1f} GB")
            elif hasattr(mx, "metal") and hasattr(mx.metal, "set_memory_limit"):
                mx.metal.set_memory_limit(mem_bytes)
                logger.info(f"Configured MLX active memory limit to {target_mem_gb:.1f} GB")
        except Exception as e:
            logger.debug(f"Could not configure MLX active memory limit: {e}")


def reclaim_metal_memory() -> None:
    """Immediately flushes freed intermediate tensors and returns Metal pool buffers to macOS."""
    import mlx.core as mx
    try:
        # Double collect breaks cyclic Python references retaining MLX/Metal arrays
        gc.collect()
        gc.collect()
        if hasattr(mx, "clear_cache"):
            mx.clear_cache()
        elif hasattr(mx, "metal") and hasattr(mx.metal, "clear_cache"):
            mx.metal.clear_cache()
        if hasattr(mx, "reset_peak_memory"):
            mx.reset_peak_memory()
    except Exception as e:
        logger.debug(f"Could not reclaim MLX Metal cache: {e}")




import json


def classify_audio_model(repo_id: str, cfg: Optional[Dict[str, Any]] = None) -> Optional[str]:
    """Classifies an audio-capable repository into 'stt', 'tts', 'multimodal_audio', or None."""
    import re

    lower = (repo_id or "").lower()
    tokens = set(re.split(r"[^a-z0-9]+", lower))
    cfg_dict = cfg if isinstance(cfg, dict) else {}
    archs = cfg_dict.get("architectures", [])
    arch = archs[0].lower() if isinstance(archs, list) and archs else ""
    model_type = str(cfg_dict.get("model_type", "")).lower()

    if "whisper" in tokens or model_type == "whisper" or "whisper" in arch:
        return "stt"

    tts_keywords = {"chatterbox", "kokoro", "dia", "csm", "orpheus", "sparktts", "marvis", "sesame"}
    if (
        (tokens & tts_keywords)
        or "spark-tts" in lower
        or model_type in tts_keywords
        or any(k in arch for k in tts_keywords)
    ):
        return "tts"

    if "audio_config" in cfg_dict:
        return "multimodal_audio"

    return None


def get_extra_models_dirs() -> List[Path]:
    """Returns explicitly configured extra local model directories via TPM_EXTRA_MODELS_DIRS.

    External removable volumes (e.g. /Volumes/MySSD/Models) are opt-in so background
    launchd services never stall their asyncio event loop on macOS Removable Volumes checks.
    """
    dirs: List[Path] = []
    env_val = os.environ.get("TPM_EXTRA_MODELS_DIRS", "")
    if env_val.strip():
        for raw in env_val.split(":"):
            raw = raw.strip()
            if raw:
                p = Path(raw).expanduser()
                if p.exists() and p.is_dir():
                    dirs.append(p)
    return dirs


def _build_model_entry(repo_id: str, model_dir: Path, source: str = "hf_cache") -> Optional[Dict[str, Any]]:
    """Inspects a model directory and returns classified metadata dict, or None if invalid."""
    skip_archs = {
        "xlmrobertaformaskedlm",
        "mbartforconditionalgeneration",
        "bertformaskedlm",
        "robertaformaskedlm",
    }

    try:
        files = [f for f in model_dir.iterdir() if not f.name.startswith("._")]
    except Exception:
        return None
    file_names = {f.name for f in files}

    lower_id = repo_id.lower()
    is_flito_repo = "flito" in lower_id
    if not files or (len(files) <= 1 and not is_flito_repo):
        return None

    # Skip sub-components / LoRA-only packs that aren't standalone models
    if "lora" in lower_id and "config.json" not in file_names:
        return None
    if "decoder" in lower_id or ("encoder" in lower_id and not any(k in file_names for k in ("text_encoder", "transformer", "config.json"))):
        return None

    config_path = model_dir / "config.json"
    cfg: Dict[str, Any] = {}
    arch = ""
    model_type = ""
    if config_path.exists():
        try:
            cfg = json.loads(config_path.read_text())
            archs = cfg.get("architectures", [])
            arch = archs[0] if isinstance(archs, list) and archs else ""
            model_type = cfg.get("model_type", "")
        except Exception:
            cfg = {}

    if model_type.lower() in skip_archs or arch.lower() in skip_archs:
        return None

    weight_exts = (".safetensors", ".npz", ".ckpt") if is_flito_repo else (".safetensors", ".npz")
    has_weights = any(f.suffix in weight_exts for f in files) or any(
        sub.is_dir() and any(sf.suffix in weight_exts and not sf.name.startswith("._") for sf in sub.iterdir())
        for sub in files if sub.is_dir()
    )
    if not has_weights:
        return None

    audio_type = classify_audio_model(repo_id, cfg)
    is_audio = audio_type is not None
    is_dedicated_audio = audio_type in ("stt", "tts")

    is_video = (
        not is_dedicated_audio
        and (
            any(k in lower_id for k in ("video", "fastframes", "wan", "phantom", "cogvideo", "ltx"))
            or "video" in model_type.lower()
            or "video" in arch.lower()
        )
    )
    is_3d = (
        not is_dedicated_audio
        and not is_video
        and (
            any(k in lower_id for k in ("3d", "hunyuan3d", "hy3d", "flito", "shap-e", "triposr", "point-e"))
            or "3d" in model_type.lower()
            or "3d" in arch.lower()
        )
    )
    is_image = (
        not is_dedicated_audio
        and not is_video
        and not is_3d
        and (
            any(k in lower_id for k in ("flux", "diffusion", "klein", "sdxl", "stable-diffusion", "z_image", "z-image", "zimage", "qwen-image", "qwen_image", "studio-image"))
            or ("bonsai" in lower_id and "image" in lower_id)
            or ("qwen" in lower_id and "image" in lower_id)
        )
    )
    is_embedding = (
        not is_dedicated_audio
        and not is_video
        and not is_3d
        and ("embedding" in lower_id or "embedding" in arch.lower())
    )
    is_draft = (
        not is_dedicated_audio
        and not is_video
        and not is_3d
        and not is_image
        and not is_embedding
        and (
            "assistant" in lower_id
            or "-mtp" in lower_id
            or "_mtp" in lower_id
            or "mtp" in arch.lower()
            or "assistant" in arch.lower()
        )
    )

    size_bytes = 0
    try:
        for f in files:
            if f.is_file():
                size_bytes += f.stat().st_size
            elif f.is_dir():
                for sf in f.iterdir():
                    if sf.is_file() and not sf.name.startswith("._"):
                        size_bytes += sf.stat().st_size
    except Exception:
        size_bytes = 0

    return {
        "repo_id": repo_id,
        "size_on_disk": size_bytes,
        "last_modified": model_dir.stat().st_mtime,
        "local_path": str(model_dir),
        "source": source,
        "is_draft": is_draft,
        "is_image": is_image,
        "is_3d": is_3d,
        "is_video": is_video,
        "is_embedding": is_embedding,
        "is_audio": is_audio,
        "audio_type": audio_type,
        "arch": arch or model_type,
    }


def get_cached_models() -> List[Dict[str, Any]]:
    """
    Scans Hugging Face cache and optional external model directories (e.g. external SSD)
    and returns valid, locally available models compatible with TPM-MLX.
    """
    models: List[Dict[str, Any]] = []
    seen_ids = set()
    seen_real_paths = set()

    # 1. Scan standard Hugging Face cache
    cache_dir = Path.home() / ".cache" / "huggingface" / "hub"
    if cache_dir.exists():
        try:
            for d in sorted(cache_dir.iterdir()):
                if not d.name.startswith("models--"):
                    continue
                repo_id = d.name.removeprefix("models--").replace("--", "/")
                snaps_dir = d / "snapshots"
                if not snaps_dir.exists():
                    continue
                snaps = [p for p in snaps_dir.iterdir() if p.is_dir()]
                if not snaps:
                    continue
                latest = max(snaps, key=lambda p: p.stat().st_mtime)
                entry = _build_model_entry(repo_id, latest, source="hf_cache")
                if entry is not None:
                    models.append(entry)
                    seen_ids.add(repo_id)
                    try:
                        seen_real_paths.add(latest.resolve())
                    except Exception:
                        pass
        except Exception as e:
            logger.warning(f"Could not scan Hugging Face cache directory: {e}")

    # 1b. Register explicit TPM_LTX_MODEL_DIR flat directory if configured (e.g. local ltx-2.5-mlx-q4)
    ltx_env = os.environ.get("TPM_LTX_MODEL_DIR", "").strip()
    if ltx_env:
        try:
            ltx_dir = Path(ltx_env).expanduser()
            if ltx_dir.is_dir():
                lower_name = ltx_dir.name.lower()
                if "2.5" in lower_name:
                    canonical_id = "dgrauet/ltx-2.5-mlx-q4"
                elif "2.3" in lower_name:
                    canonical_id = "gajesh/LTX-2.3-mlx-q4"
                else:
                    canonical_id = f"local/{ltx_dir.name}"
                try:
                    real_ltx = ltx_dir.resolve()
                except Exception:
                    real_ltx = ltx_dir
                if canonical_id not in seen_ids and real_ltx not in seen_real_paths:
                    entry = _build_model_entry(canonical_id, ltx_dir, source="local_env")
                    if entry is not None:
                        entry["is_video"] = True
                        models.append(entry)
                        seen_ids.add(canonical_id)
                        seen_real_paths.add(real_ltx)
        except Exception as e:
            logger.warning(f"Could not inspect TPM_LTX_MODEL_DIR '{ltx_env}': {e}")

    # 2. Scan extra external model directories (e.g. /Volumes/MySSD/Models)
    for extra_dir in get_extra_models_dirs():
        try:
            for d in sorted(extra_dir.iterdir()):
                if d.name.startswith(".") or not d.is_dir():
                    continue
                if d.is_symlink():
                    # Skip convenience alias symlinks pointing to sibling directories
                    try:
                        resolved_target = d.resolve()
                        if resolved_target.parent == extra_dir.resolve():
                            continue
                    except Exception:
                        continue

                if d.name.startswith("models--"):
                    repo_id = d.name.removeprefix("models--").replace("--", "/")
                    snaps_dir = d / "snapshots"
                    if snaps_dir.exists():
                        snaps = [p for p in snaps_dir.iterdir() if p.is_dir() and not p.name.startswith("._")]
                        if not snaps:
                            continue
                        target_dir = max(snaps, key=lambda p: p.stat().st_mtime)
                    else:
                        continue
                else:
                    # Flat local_dir backup on external SSD: use full path as loadable ID
                    repo_id = str(d)
                    target_dir = d

                try:
                    real_p = target_dir.resolve()
                except Exception:
                    real_p = target_dir
                if repo_id in seen_ids or real_p in seen_real_paths:
                    continue

                entry = _build_model_entry(repo_id, target_dir, source="external_ssd")
                if entry is not None:
                    models.append(entry)
                    seen_ids.add(repo_id)
                    seen_real_paths.add(real_p)
        except Exception as e:
            logger.warning(f"Could not scan extra models directory '{extra_dir}': {e}")

    return models


def apply_chat_template_fallback(
    messages: List[Dict[str, str]], 
    tokenizer: Any
) -> str:
    """
    Tries to apply chat templates to the messages list.
    Falls back to a standard format if tokenizer.chat_template is not available.
    """
    try:
        # Check if tokenizer has apply_chat_template
        if hasattr(tokenizer, "apply_chat_template") and tokenizer.chat_template is not None:
            return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    except Exception as e:
        logger.debug(f"apply_chat_template failed: {e}. Falling back to default formatting.")
        
    # Default chat template fallback formatting
    prompt = ""
    for msg in messages:
        role = msg.get("role", "user").strip().lower()
        content = msg.get("content", "").strip()
        if role == "system":
            prompt += f"<|system|>\n{content}\n"
        elif role == "user":
            prompt += f"<|user|>\n{content}\n"
        elif role == "assistant":
            prompt += f"<|assistant|>\n{content}\n"
            
    prompt += "<|assistant|>\n"
    return prompt
