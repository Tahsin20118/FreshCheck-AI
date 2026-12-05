"""Shared Django test utilities."""
import shutil
import tempfile

from django.contrib.auth import get_user_model
from django.core.files.uploadedfile import SimpleUploadedFile
from django.test import TestCase, override_settings

from predictions.models import Prediction
from predictions.tests.helpers import make_image_bytes

User = get_user_model()

HEALTHY_RESULT = {
    "predicted_class": "Apple__Healthy",
    "produce": "Apple",
    "condition": "Healthy",
    "confidence": 0.97,
    "top_predictions": [
        {"class": "Apple__Healthy", "confidence": 0.97},
        {"class": "Apple__Rotten", "confidence": 0.02},
        {"class": "Guava__Healthy", "confidence": 0.01},
    ],
}


def uploaded_jpeg(name="apple.jpg"):
    return SimpleUploadedFile(name, make_image_bytes("JPEG"), content_type="image/jpeg")


class MediaTestCase(TestCase):
    """TestCase that writes uploads to a throw-away MEDIA_ROOT."""

    @classmethod
    def setUpClass(cls):
        cls._media = tempfile.mkdtemp(prefix="freshcheck-test-media-")
        cls._override = override_settings(MEDIA_ROOT=cls._media)
        cls._override.enable()
        super().setUpClass()

    @classmethod
    def tearDownClass(cls):
        super().tearDownClass()
        cls._override.disable()
        shutil.rmtree(cls._media, ignore_errors=True)

    def make_user(self, username="alice", password="Str0ng-pass-phrase!"):
        return User.objects.create_user(username, password=password)

    def make_prediction(self, user, **overrides):
        data = dict(HEALTHY_RESULT)
        data.update(overrides)
        return Prediction.objects.create(user=user, image=uploaded_jpeg(), **data)
