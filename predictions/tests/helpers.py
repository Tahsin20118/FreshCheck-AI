"""Shared helpers for the test-suite (no Django imports on purpose)."""
import io

from PIL import Image


def make_image_bytes(fmt="JPEG", size=(64, 48), color=(200, 30, 30), mode="RGB") -> bytes:
    buf = io.BytesIO()
    Image.new(mode, size, color if mode != "RGBA" else color + (255,)).save(buf, fmt)
    return buf.getvalue()


def make_image_file(name="apple.jpg", fmt="JPEG", **kwargs):
    buf = io.BytesIO(make_image_bytes(fmt, **kwargs))
    buf.name = name
    return buf
