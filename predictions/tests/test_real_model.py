"""
Optional integration test that loads the REAL ~273 MB model.

Skipped by default. Run it with (Windows PowerShell):

    $env:RUN_REAL_MODEL_TEST = "1"; python manage.py test predictions.tests.test_real_model

or (cmd.exe):

    set RUN_REAL_MODEL_TEST=1 && python manage.py test predictions.tests.test_real_model
"""
import os
import unittest

import numpy as np
from django.conf import settings

from predictions.services import predictor as pr
from predictions.services.preprocessing import IMAGE_SIZE
from predictions.tests.helpers import make_image_file

RUN = os.environ.get("RUN_REAL_MODEL_TEST") == "1"


@unittest.skipUnless(RUN, "Set RUN_REAL_MODEL_TEST=1 to run the real-model integration test.")
class RealModelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if not settings.MODEL_PATH.is_file():
            raise unittest.SkipTest(f"Model file not found: {settings.MODEL_PATH}")
        cls.predictor = pr.FruitQualityPredictor()

    def test_model_output_matches_class_mapping(self):
        self.predictor.warm_up()
        model = self.predictor._get_model()
        self.assertEqual(model.output_shape[-1], len(self.predictor.index_to_class))
        self.assertEqual(model.input_shape[1:], (*IMAGE_SIZE, 3))

    def test_prediction_on_synthetic_image_is_a_valid_distribution(self):
        result = self.predictor.predict(make_image_file("red.jpg", color=(190, 20, 20)))
        self.assertIn(result["predicted_class"], self.predictor.index_to_class.values())
        self.assertIn(result["condition"], ("Healthy", "Rotten"))
        self.assertTrue(0.0 <= result["confidence"] <= 1.0)
        self.assertEqual(len(result["top_predictions"]), 3)
        confidences = [t["confidence"] for t in result["top_predictions"]]
        self.assertEqual(confidences, sorted(confidences, reverse=True))

    def test_full_probability_vector_sums_to_one(self):
        batch = np.random.default_rng(0).random((1, *IMAGE_SIZE, 3), dtype=np.float32)
        probs = self.predictor._get_model().predict(batch, verbose=0)[0]
        self.assertEqual(probs.shape, (28,))
        self.assertAlmostEqual(float(probs.sum()), 1.0, places=3)

    @unittest.skipUnless(os.environ.get("SAMPLE_IMAGE"), "Set SAMPLE_IMAGE=<path> to check a real photo.")
    def test_sample_image_prediction(self):
        with open(os.environ["SAMPLE_IMAGE"], "rb") as fh:
            result = self.predictor.predict(fh)
        expected = os.environ.get("SAMPLE_EXPECTED_CLASS")
        if expected:
            self.assertEqual(result["predicted_class"], expected)
