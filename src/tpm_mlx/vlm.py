# Copyright © 2026 TPM-MLX Authors. All rights reserved.

"""
VLM and multimodal helpers for TPM-MLX.
Provides parsing of OpenAI-compatible vision and audio payloads
(data URIs, input_audio base64 blocks, URLs, and safe static local paths).
"""

import io
import base64
import logging
from pathlib import Path
from typing import List, Dict, Any, Tuple, Optional

logger = logging.getLogger("tpm-mlx.vlm")


def _resolve_safe_static_audio(audio_ref: str) -> Optional[Path]:
    """Resolves a local audio path strictly inside state.static_dir (prevents path traversal)."""
    from tpm_mlx import state

    static_root = state.static_dir.resolve()
    candidates: List[Path] = []

    if "/audio/" in audio_ref:
        fname = audio_ref.split("/audio/")[-1].split("?")[0]
        candidates.append(state.audio_dir / fname)
    elif "/static/" in audio_ref:
        fname = audio_ref.split("/static/")[-1].split("?")[0]
        candidates.append(state.static_dir / fname)
    else:
        candidates.append(Path(audio_ref))

    for cand in candidates:
        try:
            resolved = cand.resolve()
            if resolved.is_relative_to(static_root) and resolved.is_file():
                return resolved
        except Exception:
            continue
    return None


def _decode_audio_part(part: Dict[str, Any]) -> Optional[Any]:
    """Decodes an OpenAI input_audio block or audio_url / data:audio URI to 16 kHz mono float32 PCM."""
    from tpm_mlx.audio_engine import decode_audio_to_pcm16k_sync

    p_type = part.get("type")
    if p_type == "input_audio" or "input_audio" in part:
        audio_info = part.get("input_audio", {})
        if not isinstance(audio_info, dict):
            logger.warning("Ignoring malformed input_audio block (expected dict).")
            return None
        b64_data = audio_info.get("data", "")
        fmt = str(audio_info.get("format", "wav") or "wav")
        if not b64_data:
            return None
        if b64_data.startswith("data:audio") and "," in b64_data:
            header, b64_data = b64_data.split(",", 1)
            if "audio/" in header:
                fmt = header.split("audio/", 1)[1].split(";", 1)[0] or fmt
        raw_bytes = base64.b64decode(b64_data)
        pcm, _ = decode_audio_to_pcm16k_sync(raw_bytes, fmt_hint=fmt)
        return pcm

    if p_type == "audio_url" or "audio_url" in part:
        info = part.get("audio_url", {})
        url = info.get("url", "") if isinstance(info, dict) else str(info)
        if not url:
            return None
        if url.startswith("data:audio") and "," in url:
            header, b64_data = url.split(",", 1)
            fmt = header.split("audio/", 1)[1].split(";", 1)[0] if "audio/" in header else "wav"
            raw_bytes = base64.b64decode(b64_data)
            pcm, _ = decode_audio_to_pcm16k_sync(raw_bytes, fmt_hint=fmt)
            return pcm
        resolved_local = _resolve_safe_static_audio(url)
        if resolved_local is not None:
            pcm, _ = decode_audio_to_pcm16k_sync(resolved_local.read_bytes(), fmt_hint=resolved_local.suffix.lstrip("."))
            return pcm
        logger.warning(f"Rejected or unresolved audio path outside static_dir: '{url[:60]}'")
        return None

    return None


def extract_multimodal_inputs(messages: List[Any]) -> Tuple[List[Dict[str, Any]], List[Any], List[Any]]:
    """
    Extracts text messages, PIL images, and 16 kHz mono float32 audio arrays
    from OpenAI multimodal messages format.
    """
    formatted_messages = []
    images = []
    audios = []

    for m in messages:
        if isinstance(m, dict):
            role = m.get("role", "user")
            content = m.get("content", "")
            tool_calls = m.get("tool_calls")
            tool_call_id = m.get("tool_call_id")
            name = m.get("name")
        else:
            role = getattr(m, "role", "user")
            content = getattr(m, "content", "")
            tool_calls = getattr(m, "tool_calls", None)
            tool_call_id = getattr(m, "tool_call_id", None)
            name = getattr(m, "name", None)

        msg_dict: Dict[str, Any] = {"role": role}
        if tool_calls is not None:
            msg_dict["tool_calls"] = [
                tc if isinstance(tc, dict) else (tc.model_dump() if hasattr(tc, "model_dump") else tc.__dict__)
                for tc in tool_calls
            ]
        if tool_call_id is not None:
            msg_dict["tool_call_id"] = tool_call_id
        if name is not None:
            msg_dict["name"] = name

        if content is None:
            msg_dict["content"] = ""
            formatted_messages.append(msg_dict)
        elif isinstance(content, str):
            msg_dict["content"] = content
            formatted_messages.append(msg_dict)
        elif isinstance(content, list):
            text_parts = []
            for part in content:
                if isinstance(part, dict):
                    p_type = part.get("type")
                    if p_type == "text" or ("text" in part and p_type is None):
                        text_parts.append(part.get("text", ""))
                    elif p_type in ("input_audio", "audio_url") or "input_audio" in part or "audio_url" in part:
                        try:
                            pcm = _decode_audio_part(part)
                            if pcm is not None:
                                audios.append(pcm)
                        except Exception as ex:
                            logger.warning(f"Failed to decode input audio block: {ex}")
                    elif p_type == "image_url" or "image_url" in part or "url" in part:
                        img_info = part.get("image_url", {}) if "image_url" in part else part
                        img_url = img_info.get("url", "") if isinstance(img_info, dict) else str(img_info)
                        if img_url:
                            if img_url.startswith("data:audio"):
                                try:
                                    pcm = _decode_audio_part({"type": "audio_url", "audio_url": {"url": img_url}})
                                    if pcm is not None:
                                        audios.append(pcm)
                                except Exception as ex:
                                    logger.warning(f"Failed to decode data:audio URI: {ex}")
                                continue
                            try:
                                from PIL import Image
                                from tpm_mlx import state

                                # Check local disk paths first to avoid loopback HTTP request deadlocks
                                resolved_local = None
                                if "/images/uploads/" in img_url:
                                    fname = img_url.split("/images/uploads/")[-1].split("?")[0]
                                    cand = state.images_dir / "uploads" / fname
                                    if cand.exists():
                                        resolved_local = cand
                                elif "/images/" in img_url:
                                    fname = img_url.split("/images/")[-1].split("?")[0]
                                    cand = state.images_dir / fname
                                    if cand.exists():
                                        resolved_local = cand
                                elif "/static/" in img_url:
                                    fname = img_url.split("/static/")[-1].split("?")[0]
                                    cand = state.static_dir / fname
                                    if cand.exists():
                                        resolved_local = cand
                                else:
                                    cand_direct = Path(img_url)
                                    if cand_direct.exists():
                                        resolved_local = cand_direct

                                if resolved_local and resolved_local.exists():
                                    images.append(Image.open(resolved_local))
                                elif img_url.startswith("data:image"):
                                    header, base64_data = img_url.split(",", 1)
                                    img_bytes = base64.b64decode(base64_data)
                                    images.append(Image.open(io.BytesIO(img_bytes)))
                                elif img_url.startswith("http://") or img_url.startswith("https://"):
                                    import requests
                                    resp = requests.get(img_url, timeout=10)
                                    images.append(Image.open(io.BytesIO(resp.content)))
                                else:
                                    logger.warning(f"Could not resolve local image path from: '{img_url}'")
                            except Exception as ex:
                                logger.warning(f"Failed to load image from {img_url[:30]}...: {ex}")
            msg_dict["content"] = " ".join(text_parts)
            formatted_messages.append(msg_dict)
        else:
            msg_dict["content"] = str(content)
            formatted_messages.append(msg_dict)

    return formatted_messages, images, audios


def extract_text_and_images(messages: List[Any]) -> Tuple[List[Dict[str, Any]], List[Any]]:
    """
    Backwards-compatible helper returning (formatted_messages, images).
    """
    formatted_messages, images, _ = extract_multimodal_inputs(messages)
    return formatted_messages, images


# Backwards compatibility alias
_extract_text_and_images = extract_text_and_images
