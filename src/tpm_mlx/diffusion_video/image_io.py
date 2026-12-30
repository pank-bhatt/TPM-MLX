# Copyright © 2026 TPM-MLX Authors. All rights reserved.
# Licensed under the MIT License.

"""Safe image input resolution and aspect-ratio matching for Image-to-Video remix."""

from __future__ import annotations

import base64
import binascii
import io
import re
import time
import uuid
from pathlib import Path
from typing import Optional, Tuple, Union
from urllib.parse import unquote, urlparse

from PIL import Image, ImageOps, UnidentifiedImageError

MAX_REMIX_IMAGE_BYTES = 20 * 1024 * 1024  # 20 MB

_DATA_URI_RE = re.compile(
    r"^data:image/(png|jpeg|jpg|webp);base64,(.+)$",
    re.IGNORECASE | re.DOTALL,
)
_MIME_TO_EXT = {
    "png": ".png",
    "jpeg": ".jpg",
    "jpg": ".jpg",
    "webp": ".webp",
}
_FORMAT_TO_EXT = {
    "PNG": ".png",
    "JPEG": ".jpg",
    "WEBP": ".webp",
}
_LOCAL_HOSTS = frozenset({"localhost", "127.0.0.1", "0.0.0.0", "::1"})


def _get_images_root() -> Path:
    from tpm_mlx import state

    root = state.images_dir.resolve()
    root.mkdir(parents=True, exist_ok=True)
    return root


def _public_url_if_under_images(path: Path, images_root: Path) -> Optional[str]:
    try:
        rel = path.resolve().relative_to(images_root)
        return f"/images/{rel.as_posix()}"
    except ValueError:
        return None


def _validate_image_bytes(data: bytes) -> str:
    """Validates raw image bytes via PIL and returns a normalized file extension."""
    if not data:
        raise ValueError("Image data is empty.")
    if len(data) > MAX_REMIX_IMAGE_BYTES:
        raise ValueError(
            f"Image exceeds maximum allowed size of {MAX_REMIX_IMAGE_BYTES // (1024 * 1024)} MB."
        )
    try:
        with Image.open(io.BytesIO(data)) as img:
            fmt = (img.format or "").upper()
            img.verify()
    except (UnidentifiedImageError, OSError, SyntaxError, ValueError) as exc:
        raise ValueError(f"Invalid or corrupted image file: {exc}") from exc
    return _FORMAT_TO_EXT.get(fmt, ".png")


def _validate_existing_image_file(path: Path) -> None:
    """Validates that an existing file on disk is a readable image."""
    if path.stat().st_size > MAX_REMIX_IMAGE_BYTES:
        raise ValueError(
            f"Image exceeds maximum allowed size of {MAX_REMIX_IMAGE_BYTES // (1024 * 1024)} MB."
        )
    try:
        with Image.open(path) as img:
            img.verify()
    except (UnidentifiedImageError, OSError, SyntaxError, ValueError) as exc:
        raise ValueError(f"Invalid or corrupted image file '{path.name}': {exc}") from exc


def save_uploaded_remix_image(
    filename: Optional[str],
    data: bytes,
    uploads_dir: Optional[Path] = None,
) -> Tuple[Path, str]:
    """Validates and saves uploaded remix image bytes, returning `(local_path, public_url)`."""
    detected_ext = _validate_image_bytes(data)
    ext = Path(filename or "").suffix.lower()
    if ext not in (".png", ".jpg", ".jpeg", ".webp"):
        ext = detected_ext
    if ext == ".jpeg":
        ext = ".jpg"

    images_root = _get_images_root()
    target_dir = Path(uploads_dir).resolve() if uploads_dir is not None else (images_root / "uploads")
    target_dir.mkdir(parents=True, exist_ok=True)

    dest_name = f"remix_{int(time.time())}_{uuid.uuid4().hex[:8]}{ext}"
    dest_path = target_dir / dest_name
    dest_path.write_bytes(data)

    public_url = _public_url_if_under_images(dest_path, images_root) or f"/images/uploads/{dest_name}"
    return dest_path, public_url


def resolve_input_image_path(
    image_ref: str,
    uploads_dir: Optional[Path] = None,
) -> Tuple[Path, Optional[str]]:
    """Resolves a user-supplied image reference to `(local_path, public_url)`.

    Supported forms:
      1. Base64 data URI (`data:image/(png|jpeg|jpg|webp);base64,...`)
      2. Server-relative `/images/...` URL (or `http://localhost.../images/...`)
      3. Existing local filesystem path
    """
    if not image_ref or not str(image_ref).strip():
        raise ValueError("Image reference cannot be empty.")

    raw = str(image_ref).strip()
    images_root = _get_images_root()

    # 1. Base64 data URI
    if raw.lower().startswith("data:"):
        match = _DATA_URI_RE.match(raw)
        if not match:
            raise ValueError(
                "Unsupported data URI format. Expected data:image/(png|jpeg|jpg|webp);base64,..."
            )
        mime_subtype, b64_payload = match.group(1).lower(), match.group(2).strip()
        # Reject obviously oversized base64 strings before decoding (~4/3 expansion)
        max_b64_len = (MAX_REMIX_IMAGE_BYTES * 4) // 3 + 1024
        if len(b64_payload) > max_b64_len:
            raise ValueError(
                f"Image exceeds maximum allowed size of {MAX_REMIX_IMAGE_BYTES // (1024 * 1024)} MB."
            )
        try:
            decoded = base64.b64decode(b64_payload, validate=True)
        except (binascii.Error, ValueError) as exc:
            raise ValueError(f"Invalid base64 image payload: {exc}") from exc

        ext = _MIME_TO_EXT.get(mime_subtype, ".png")
        return save_uploaded_remix_image(f"remix{ext}", decoded, uploads_dir=uploads_dir)

    # 2. HTTP(S) URL: only allow localhost/127.0.0.1 pointing at /images/...
    if raw.lower().startswith(("http://", "https://")):
        parsed = urlparse(raw)
        host = (parsed.hostname or "").lower()
        if host not in _LOCAL_HOSTS or not parsed.path.startswith("/images/"):
            raise ValueError(
                f"Remote image URLs are not supported ('{raw}'). "
                "Upload via POST /v1/upload_image, POST /v1/video/remix, or pass a base64 data URI."
            )
        raw = unquote(parsed.path)

    # 3. Server-relative /images/... path (strict traversal protection)
    if raw.startswith("/images/"):
        rel_str = unquote(raw[len("/images/"):])
        if not rel_str or "\x00" in rel_str:
            raise ValueError(f"Invalid image URL path: '{raw}'.")
        # Normalize against images_root and reject any escape outside it
        candidate = (images_root / rel_str).resolve()
        if not candidate.is_relative_to(images_root):
            raise ValueError(f"Path traversal rejected for image reference: '{raw}'.")
        if not candidate.is_file():
            raise FileNotFoundError(f"Image not found: '{raw}'.")
        _validate_existing_image_file(candidate)
        return candidate, f"/images/{candidate.relative_to(images_root).as_posix()}"

    # 4. Existing local filesystem path
    if "\x00" in raw:
        raise ValueError("Invalid null byte in image path.")
    raw_path = Path(raw).expanduser()
    resolved = raw_path.resolve()
    if not resolved.is_file():
        if ".." in raw_path.parts:
            raise ValueError(f"Invalid image path: '{raw}'.")
        raise FileNotFoundError(f"Image file not found: '{raw}'.")
    _validate_existing_image_file(resolved)
    return resolved, _public_url_if_under_images(resolved, images_root)


def compute_auto_aspect_size(
    image_path: Union[str, Path],
    target_width: int,
    target_height: int,
    divisor: int = 64,
    max_dim: int = 1920,
) -> Tuple[int, int]:
    """Computes video `(width, height)` matching the input image's true aspect ratio.

    Applies EXIF orientation transpose so portrait phone photos use their displayed
    aspect ratio, preserves the requested pixel budget, and snaps both sides to
    multiples of `divisor` (64 for LTX-2.3/2.5 two-stage, 32 for Wan/legacy).
    """
    div = max(1, int(divisor))
    with Image.open(image_path) as img:
        oriented = ImageOps.exif_transpose(img)
        img_w, img_h = oriented.size

    if img_w <= 0 or img_h <= 0:
        return (
            max(div, (int(target_width) // div) * div),
            max(div, (int(target_height) // div) * div),
        )

    target_area = max(div * div, int(target_width) * int(target_height))
    aspect = img_w / img_h

    raw_w = (target_area * aspect) ** 0.5
    raw_h = (target_area / aspect) ** 0.5

    # Snap to nearest divisor while keeping within [div, max_dim]
    w = max(div, min(max_dim, round(raw_w / div) * div))
    h = max(div, min(max_dim, round(raw_h / div) * div))
    return int(w), int(h)
