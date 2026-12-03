"""Upload validation and normalization.

The browser upload is untrusted.  We verify the declared type, the file
signature, and the decoded image before the face analyzer ever sees it, then
re-encode to a clean JPEG.  Re-encoding strips EXIF and other metadata, bounds
the pixel dimensions, and removes animation.
"""

from __future__ import annotations

import io
from pathlib import Path
from typing import Optional, Tuple

from PIL import Image, ImageOps, UnidentifiedImageError

from voix.api.config import ApiSettings
from voix.api.errors import (
    IMAGE_TOO_LARGE,
    IMAGE_TOO_SMALL,
    INVALID_IMAGE,
    PAYLOAD_TOO_LARGE,
    UNSUPPORTED_MEDIA_TYPE,
    ApiError,
)

_JPEG_MAGIC = b"\xff\xd8\xff"
_PNG_MAGIC = b"\x89PNG\r\n\x1a\n"
_RIFF_MAGIC = b"RIFF"
_WEBP_MAGIC = b"WEBP"

_FORMATS = {
    "JPEG": ("image/jpeg", ".jpg"),
    "PNG": ("image/png", ".png"),
    "WEBP": ("image/webp", ".webp"),
}

_ALLOWED_CONTENT_TYPES = {
    "image/jpeg": "JPEG",
    "image/jpg": "JPEG",
    "image/png": "PNG",
    "image/webp": "WEBP",
}


def _normalized_content_type(content_type: Optional[str]) -> Optional[str]:
    if not content_type:
        return None
    return content_type.split(";", 1)[0].strip().lower()


def _detected_format(data: bytes) -> Optional[str]:
    if data.startswith(_JPEG_MAGIC):
        return "JPEG"
    if data.startswith(_PNG_MAGIC):
        return "PNG"
    if (
        len(data) >= 12
        and data.startswith(_RIFF_MAGIC)
        and data[8:12] == _WEBP_MAGIC
    ):
        return "WEBP"
    return None


def _validate_metadata(data: bytes, settings: ApiSettings) -> Tuple[int, int]:
    """Read only the image header, so a decompression bomb is rejected early."""
    try:
        with Image.open(io.BytesIO(data)) as probe:
            if getattr(probe, "n_frames", 1) > 1 or getattr(
                probe, "is_animated", False
            ):
                raise ApiError(
                    400,
                    INVALID_IMAGE,
                    "Animated images are not supported. Upload a single still image.",
                )
            width, height = probe.size
            probe.verify()
    except ApiError:
        raise
    except (UnidentifiedImageError, OSError, ValueError, Image.DecompressionBombError):
        raise ApiError(
            400,
            INVALID_IMAGE,
            "The uploaded file is not a valid image.",
        ) from None

    if width < settings.min_image_dimension or height < settings.min_image_dimension:
        raise ApiError(
            400,
            IMAGE_TOO_SMALL,
            f"Image must be at least {settings.min_image_dimension}x"
            f"{settings.min_image_dimension} pixels.",
        )
    if width > settings.max_image_dimension or height > settings.max_image_dimension:
        raise ApiError(
            400,
            IMAGE_TOO_LARGE,
            f"Image must be at most {settings.max_image_dimension}x"
            f"{settings.max_image_dimension} pixels.",
        )
    return width, height


def _to_clean_rgb(image: Image.Image) -> Image.Image:
    """Flatten transparency and drop every metadata block."""
    image = ImageOps.exif_transpose(image)
    has_alpha = image.mode in ("RGBA", "LA") or (
        image.mode == "P" and "transparency" in image.info
    )
    if has_alpha:
        rgba = image.convert("RGBA")
        background = Image.new("RGB", rgba.size, (255, 255, 255))
        background.paste(rgba, mask=rgba.getchannel("A"))
        return background
    return image.convert("RGB")


def save_validated_image(
    data: bytes,
    content_type: Optional[str],
    destination: Path,
    settings: ApiSettings,
) -> Path:
    """Validate ``data`` and write a normalized JPEG to ``destination``."""
    if not data:
        raise ApiError(400, INVALID_IMAGE, "The uploaded image is empty.")
    if len(data) > settings.max_upload_bytes:
        raise ApiError(
            413,
            PAYLOAD_TOO_LARGE,
            f"Image exceeds the {settings.max_upload_bytes // (1024 * 1024)} MB limit.",
        )

    declared = _normalized_content_type(content_type)
    declared_format = _ALLOWED_CONTENT_TYPES.get(declared or "")
    if declared_format is None:
        raise ApiError(
            415,
            UNSUPPORTED_MEDIA_TYPE,
            "Use a JPEG, PNG, or WebP image.",
        )

    detected_format = _detected_format(data)
    if detected_format is None or detected_format != declared_format:
        raise ApiError(
            415,
            UNSUPPORTED_MEDIA_TYPE,
            "The uploaded file does not match its declared image type.",
        )

    _validate_metadata(data, settings)

    try:
        with Image.open(io.BytesIO(data)) as source:
            source.load()
            image = _to_clean_rgb(source)
    except (UnidentifiedImageError, OSError, ValueError, Image.DecompressionBombError):
        raise ApiError(
            400,
            INVALID_IMAGE,
            "The uploaded image could not be decoded.",
        ) from None

    width, height = image.size
    longest = max(width, height)
    if longest > settings.max_output_dimension:
        scale = settings.max_output_dimension / float(longest)
        image = image.resize(
            (max(1, int(width * scale)), max(1, int(height * scale))),
            Image.Resampling.LANCZOS,
        )

    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    try:
        image.save(destination, format="JPEG", quality=92, optimize=True)
    except OSError:
        raise ApiError(
            500,
            INVALID_IMAGE,
            "The uploaded image could not be stored.",
        ) from None
    finally:
        image.close()

    if not destination.is_file() or destination.stat().st_size == 0:
        raise ApiError(
            500,
            INVALID_IMAGE,
            "The uploaded image could not be stored.",
        )
    return destination
