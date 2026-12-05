import io
import unittest

import numpy as np
from PIL import Image

from predictions.services import preprocessing as pp
from predictions.tests.helpers import make_image_bytes, make_image_file


class PreprocessImageTests(unittest.TestCase):
    def test_output_shape_dtype_and_range(self):
        arr = pp.preprocess_image(Image.new("RGB", (300, 120), (255, 255, 255)))
        self.assertEqual(arr.shape, (1, 224, 224, 3))
        self.assertEqual(arr.dtype, np.float32)
        self.assertAlmostEqual(float(arr.max()), 1.0)   # 255 / 255
        self.assertAlmostEqual(float(arr.min()), 1.0)

    def test_scaling_is_divide_by_255_not_resnet_preprocess_input(self):
        # resnet_v2.preprocess_input would map 0..255 to -1..1; we must stay in 0..1.
        black = pp.preprocess_image(Image.new("RGB", (10, 10), (0, 0, 0)))
        gray = pp.preprocess_image(Image.new("RGB", (10, 10), (51, 51, 51)))
        self.assertEqual(float(black.min()), 0.0)
        self.assertAlmostEqual(float(gray[0, 0, 0, 0]), 0.2, places=6)

    def test_rgba_and_grayscale_are_converted_to_three_channels(self):
        for mode in ("RGBA", "L", "P"):
            arr = pp.preprocess_image(Image.new(mode, (50, 50)))
            self.assertEqual(arr.shape, (1, 224, 224, 3), mode)


class ValidateImageFileTests(unittest.TestCase):
    def test_accepts_supported_formats(self):
        for name, fmt in (("a.jpg", "JPEG"), ("a.jpeg", "JPEG"), ("a.png", "PNG"), ("a.webp", "WEBP")):
            f = make_image_file(name, fmt)
            self.assertEqual(pp.validate_image_file(f, name, size=len(f.getvalue())), fmt)
            self.assertEqual(f.tell(), 0)  # pointer reset

    def test_extension_check_is_case_insensitive(self):
        f = make_image_file("APPLE.JPG")
        self.assertEqual(pp.validate_image_file(f, "APPLE.JPG"), "JPEG")

    def test_rejects_unsupported_extension(self):
        for name in ("a.gif", "a.bmp", "a.txt", "a.exe", "noextension"):
            with self.assertRaises(pp.ImageValidationError, msg=name):
                pp.validate_image_file(make_image_file(name), name)

    def test_rejects_text_file_renamed_to_jpg(self):
        f = io.BytesIO(b"this is not an image at all")
        with self.assertRaises(pp.ImageValidationError):
            pp.validate_image_file(f, "fake.jpg", size=27)

    def test_rejects_real_image_in_disallowed_format_with_allowed_extension(self):
        f = make_image_file("sneaky.png", "GIF")
        with self.assertRaises(pp.ImageValidationError):
            pp.validate_image_file(f, "sneaky.png")

    def test_rejects_oversized_file(self):
        f = make_image_file("a.jpg")
        with self.assertRaises(pp.ImageValidationError) as ctx:
            pp.validate_image_file(f, "a.jpg", size=11 * 1024 * 1024, max_bytes=10 * 1024 * 1024)
        self.assertIn("10 MB", str(ctx.exception))

    def test_rejects_empty_file(self):
        with self.assertRaises(pp.ImageValidationError):
            pp.validate_image_file(io.BytesIO(b""), "a.jpg", size=0)

    def test_rejects_truncated_corrupted_image(self):
        data = make_image_bytes("PNG", size=(200, 200))
        corrupted = io.BytesIO(data[: len(data) // 2])
        with self.assertRaises(pp.ImageValidationError):
            pp.validate_image_file(corrupted, "broken.png")

    def test_rejects_excessive_dimensions(self):
        original = pp.MAX_IMAGE_PIXELS
        pp.MAX_IMAGE_PIXELS = 100  # make a 64x48 image "too large"
        try:
            with self.assertRaises(pp.ImageValidationError):
                pp.validate_image_file(make_image_file("a.jpg"), "a.jpg")
        finally:
            pp.MAX_IMAGE_PIXELS = original

    def test_load_image_roundtrip(self):
        img = pp.load_image(make_image_file("a.png", "PNG"))
        self.assertEqual(img.size, (64, 48))

    def test_load_image_raises_validation_error_for_garbage(self):
        with self.assertRaises(pp.ImageValidationError):
            pp.load_image(io.BytesIO(b"garbage"))


if __name__ == "__main__":
    unittest.main()
