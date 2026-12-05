"""
Image validation and preprocessing for the FreshCheck AI model.

The model was trained (see ML_project.ipynb) on images that were

    1. converted to RGB,
    2. resized to 224 x 224,
    3. rescaled with ``1./255`` (pixel values in [0, 1]).

``tf.keras.applications.resnet_v2.preprocess_input`` was NOT used in training
and must NOT be used here: it scales pixels to [-1, 1] and would give wrong
predictions.

This module has no Django or TensorFlow dependency so it can be tested alone.
"""
from __future__ import annotations

import os
from typing import BinaryIO

import numpy as np
from PIL import Image, UnidentifiedImageError

IMAGE_SIZE = (224, 224)
ALLOWED_EXTENSIONS = (".jpg", ".jpeg", ".png", ".webp")
# Pillow format names that correspond to the allowed extensions.
ALLOWED_FORMATS = ("JPEG", "PNG", "WEBP")
DEFAULT_MAX_UPLOAD_BYTES = 10 * 1024 * 1024
# Guard against "decompression bombs" (tiny files that expand to huge images).
MAX_IMAGE_PIXELS = 50_000_000


class ImageValidationError(ValueError):
    """The uploaded file is not an acceptable image. The message is user-safe."""


def validate_image_file(
    file_obj: BinaryIO,
    filename: str,
    size: int | None = None,
    max_bytes: int = DEFAULT_MAX_UPLOAD_BYTES,
) -> str:
    """
    Validate an uploaded image and return its real Pillow format
    (``"JPEG"``, ``"PNG"`` or ``"WEBP"``).

    Checks: file extension, size limit, that the content really is an image
    (not just a renamed file), allowed real format, sane dimensions, and that
    the image data is not corrupted.  The file pointer is reset afterwards.
    """
    ext = os.path.splitext(filename or "")[1].lower()
    if ext not in ALLOWED_EXTENSIONS:
        raise ImageValidationError(
            "Unsupported file type. Please upload a JPG, JPEG, PNG or WEBP image."
        )

    if size is not None:
        if size == 0:
            raise ImageValidationError("The uploaded file is empty.")
        if size > max_bytes:
            raise ImageValidationError(
                f"The file is too large. Maximum size is {max_bytes // (1024 * 1024)} MB."
            )

    try:
        file_obj.seek(0)
        with Image.open(file_obj) as img:
            real_format = img.format
            width, height = img.size
            if real_format not in ALLOWED_FORMATS:
                raise ImageValidationError(
                    "The file content is not a supported image format "
                    "(JPG, PNG or WEBP)."
                )
            if width < 1 or height < 1 or width * height > MAX_IMAGE_PIXELS:
                raise ImageValidationError("The image dimensions are not supported.")
            img.verify()  # detects truncated / corrupted data
        # verify() leaves the image unusable, so fully decode a fresh copy once
        # to catch errors that only appear while decoding pixel data.
        file_obj.seek(0)
        with Image.open(file_obj) as img:
            img.load()
    except ImageValidationError:
        raise
    except (UnidentifiedImageError, Image.DecompressionBombError):
        raise ImageValidationError(
            "The file could not be read as an image. It may be corrupted."
        ) from None
    except (OSError, SyntaxError, ValueError, EOFError):
        raise ImageValidationError(
            "The image appears to be corrupted and could not be processed."
        ) from None
    finally:
        try:
            file_obj.seek(0)
        except Exception:  # pragma: no cover - non-seekable stream
            pass

    return real_format


def load_image(file_obj: BinaryIO) -> Image.Image:
    """Open an (already validated) image and fully decode it into memory."""
    try:
        file_obj.seek(0)
        img = Image.open(file_obj)
        img.load()
    except (UnidentifiedImageError, OSError, SyntaxError, ValueError, EOFError) as exc:
        raise ImageValidationError(
            "The image could not be read. It may be corrupted."
        ) from exc
    finally:
        try:
            file_obj.seek(0)
        except Exception:  # pragma: no cover
            pass
    return img


def preprocess_image(image: Image.Image) -> np.ndarray:
    """
    Convert a PIL image into the model input: shape (1, 224, 224, 3),
    float32, values in [0, 1].

    Mirrors the training pipeline: convert("RGB") -> resize((224, 224))
    -> array / 255.0.
    """
    image = image.convert("RGB")
    image = image.resize(IMAGE_SIZE)
    array = np.asarray(image, dtype=np.float32) / 255.0
    return np.expand_dims(array, axis=0)
