import os
from unittest import mock

from django.test import override_settings
from django.urls import reverse
from django.core.files.uploadedfile import SimpleUploadedFile

from predictions.models import Prediction
from predictions.services.predictor import InferenceError, ModelLoadError, ModelNotFoundError
from predictions.tests.base import HEALTHY_RESULT, MediaTestCase, uploaded_jpeg
from predictions.tests.helpers import make_image_bytes

PATCH_PREDICTOR = "predictions.views.get_predictor"

ROTTEN_RESULT = {
    "predicted_class": "Banana__Rotten", "produce": "Banana", "condition": "Rotten",
    "confidence": 0.88,
    "top_predictions": [
        {"class": "Banana__Rotten", "confidence": 0.88},
        {"class": "Banana__Healthy", "confidence": 0.1},
        {"class": "Mango__Rotten", "confidence": 0.02},
    ],
}


class UploadViewTests(MediaTestCase):
    def setUp(self):
        self.user = self.make_user()
        self.client.force_login(self.user)
        self.url = reverse("predictions:upload")

    def post_file(self, upload, result=None, side_effect=None):
        with mock.patch(PATCH_PREDICTOR) as get_predictor:
            predict = get_predictor.return_value.predict
            if side_effect:
                predict.side_effect = side_effect
            else:
                predict.return_value = dict(result or HEALTHY_RESULT)
            response = self.client.post(self.url, {"image": upload})
        return response, predict

    def test_upload_page_loads(self):
        response = self.client.get(self.url)
        self.assertEqual(response.status_code, 200)
        self.assertContains(response, "csrfmiddlewaretoken")

    def test_valid_upload_creates_prediction_and_redirects_to_result(self):
        response, predict = self.post_file(uploaded_jpeg())
        prediction = Prediction.objects.get()
        self.assertRedirects(response, reverse("predictions:detail", args=[prediction.pk]))
        predict.assert_called_once()
        self.assertEqual(prediction.user, self.user)
        self.assertEqual(prediction.predicted_class, "Apple__Healthy")
        self.assertEqual(prediction.condition, "Healthy")
        self.assertAlmostEqual(prediction.confidence, 0.97)
        self.assertEqual(prediction.top_predictions, HEALTHY_RESULT["top_predictions"])
        prediction.image.open("rb")
        self.assertEqual(prediction.image.read(), make_image_bytes("JPEG"))  # whole file saved
        prediction.image.close()

    def test_rotten_result_is_stored(self):
        self.post_file(uploaded_jpeg(), result=ROTTEN_RESULT)
        prediction = Prediction.objects.get()
        self.assertEqual((prediction.produce, prediction.condition), ("Banana", "Rotten"))

    def test_invalid_extension_rejected(self):
        bad = SimpleUploadedFile("notes.txt", b"hello", content_type="text/plain")
        response, predict = self.post_file(bad)
        self.assertEqual(response.status_code, 200)
        self.assertContains(response, "Unsupported file type")
        self.assertEqual(Prediction.objects.count(), 0)
        predict.assert_not_called()

    def test_text_file_disguised_as_image_rejected(self):
        fake = SimpleUploadedFile("fake.jpg", b"definitely not an image", content_type="image/jpeg")
        response, predict = self.post_file(fake)
        self.assertEqual(response.status_code, 200)
        self.assertEqual(Prediction.objects.count(), 0)
        predict.assert_not_called()

    def test_corrupted_image_rejected(self):
        data = make_image_bytes("PNG", size=(200, 200))
        broken = SimpleUploadedFile("broken.png", data[: len(data) // 2], content_type="image/png")
        response, predict = self.post_file(broken)
        self.assertEqual(response.status_code, 200)
        self.assertEqual(Prediction.objects.count(), 0)
        predict.assert_not_called()

    @override_settings(MAX_UPLOAD_SIZE_BYTES=200)
    def test_oversized_file_rejected(self):
        big = SimpleUploadedFile("big.jpg", make_image_bytes("JPEG", size=(300, 300)), content_type="image/jpeg")
        response, predict = self.post_file(big)
        self.assertContains(response, "too large")
        self.assertEqual(Prediction.objects.count(), 0)
        predict.assert_not_called()

    def test_missing_file_shows_error(self):
        response = self.client.post(self.url, {})
        self.assertEqual(response.status_code, 200)
        self.assertContains(response, "Please choose an image")

    def test_model_file_missing_shows_clear_error_and_saves_nothing(self):
        response, _ = self.post_file(
            uploaded_jpeg(), side_effect=ModelNotFoundError("The prediction model file (resnet_model.h5) was not found."))
        self.assertEqual(response.status_code, 200)
        self.assertEqual(Prediction.objects.count(), 0)
        self.assertContains(response, "Analysis failed")
        self.assertContains(response, "model file")

    def test_model_load_and_inference_failures_are_handled(self):
        for error in (ModelLoadError("could not be loaded"), InferenceError("failed while analysing")):
            response, _ = self.post_file(uploaded_jpeg(), side_effect=error)
            self.assertEqual(response.status_code, 200)
            self.assertEqual(Prediction.objects.count(), 0)

    def test_login_required_for_upload(self):
        self.client.logout()
        self.assertEqual(self.client.get(self.url).status_code, 302)
        self.assertEqual(self.client.post(self.url, {"image": uploaded_jpeg()}).status_code, 302)
        self.assertEqual(Prediction.objects.count(), 0)


class DetailAndHistoryTests(MediaTestCase):
    def setUp(self):
        self.alice = self.make_user("alice")
        self.bob = self.make_user("bob")
        self.client.force_login(self.alice)

    def test_result_page_shows_prediction_details(self):
        p = self.make_prediction(self.alice)
        response = self.client.get(reverse("predictions:detail", args=[p.pk]))
        self.assertEqual(response.status_code, 200)
        self.assertContains(response, "Apple")
        self.assertContains(response, "Healthy")
        self.assertContains(response, "97.0%")
        self.assertContains(response, "Top 3 predictions")
        self.assertContains(response, "Guava - Healthy")
        self.assertContains(response, "not a guarantee")
        self.assertContains(response, reverse("predictions:image", args=[p.pk]))
        self.assertNotContains(response, "not very sure")

    def test_low_confidence_warning_is_shown(self):
        p = self.make_prediction(self.alice, confidence=0.35)
        response = self.client.get(reverse("predictions:detail", args=[p.pk]))
        self.assertContains(response, "not very sure")

    def test_history_lists_only_own_predictions(self):
        mine = self.make_prediction(self.alice)
        theirs = self.make_prediction(self.bob, **ROTTEN_RESULT)
        response = self.client.get(reverse("predictions:history"))
        self.assertEqual(list(response.context["page_obj"]), [mine])
        self.assertNotContains(response, reverse("predictions:detail", args=[theirs.pk]))

    def test_history_filter_by_condition(self):
        self.make_prediction(self.alice)
        rotten = self.make_prediction(self.alice, **ROTTEN_RESULT)
        response = self.client.get(reverse("predictions:history"), {"condition": "Rotten"})
        self.assertEqual(list(response.context["page_obj"]), [rotten])

    def test_history_empty_state(self):
        response = self.client.get(reverse("predictions:history"))
        self.assertContains(response, "No predictions yet")

    def test_history_is_paginated(self):
        for _ in range(13):
            self.make_prediction(self.alice)
        response = self.client.get(reverse("predictions:history"))
        self.assertEqual(len(response.context["page_obj"]), 12)
        self.assertEqual(len(self.client.get(reverse("predictions:history"), {"page": 2}).context["page_obj"]), 1)


class OwnershipAndDeletionTests(MediaTestCase):
    def setUp(self):
        self.alice = self.make_user("alice")
        self.bob = self.make_user("bob")
        self.bobs = self.make_prediction(self.bob)
        self.client.force_login(self.alice)

    def test_other_users_result_page_is_404(self):
        self.assertEqual(self.client.get(reverse("predictions:detail", args=[self.bobs.pk])).status_code, 404)

    def test_other_users_image_is_404(self):
        self.assertEqual(self.client.get(reverse("predictions:image", args=[self.bobs.pk])).status_code, 404)

    def test_cannot_delete_other_users_prediction(self):
        response = self.client.post(reverse("predictions:delete", args=[self.bobs.pk]))
        self.assertEqual(response.status_code, 404)
        self.assertTrue(Prediction.objects.filter(pk=self.bobs.pk).exists())

    def test_uploads_are_not_publicly_served_by_media_url(self):
        self.assertEqual(self.client.get("/media/" + self.bobs.image.name).status_code, 404)

    def test_owner_can_view_image(self):
        mine = self.make_prediction(self.alice)
        response = self.client.get(reverse("predictions:image", args=[mine.pk]))
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response["Content-Type"], "image/jpeg")
        self.assertEqual(b"".join(response.streaming_content), make_image_bytes("JPEG"))

    def test_anonymous_cannot_view_image(self):
        self.client.logout()
        response = self.client.get(reverse("predictions:image", args=[self.bobs.pk]))
        self.assertEqual(response.status_code, 302)
        self.assertIn(reverse("accounts:login"), response["Location"])

    def test_owner_can_delete_prediction_and_file(self):
        mine = self.make_prediction(self.alice)
        path = mine.image.path
        response = self.client.post(reverse("predictions:delete", args=[mine.pk]))
        self.assertRedirects(response, reverse("predictions:history"))
        self.assertFalse(Prediction.objects.filter(pk=mine.pk).exists())
        self.assertFalse(os.path.exists(path))

    def test_delete_requires_post(self):
        mine = self.make_prediction(self.alice)
        self.assertEqual(self.client.get(reverse("predictions:delete", args=[mine.pk])).status_code, 405)
        self.assertTrue(Prediction.objects.filter(pk=mine.pk).exists())


class DashboardTests(MediaTestCase):
    def setUp(self):
        self.alice = self.make_user("alice")
        self.bob = self.make_user("bob")
        self.client.force_login(self.alice)

    def test_empty_dashboard_shows_empty_state(self):
        response = self.client.get(reverse("dashboard"))
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.context["total"], 0)
        self.assertContains(response, "No predictions yet")

    def test_statistics_come_from_the_users_database_records(self):
        self.make_prediction(self.alice)
        self.make_prediction(self.alice)
        self.make_prediction(self.alice, **ROTTEN_RESULT)
        self.make_prediction(self.bob, **ROTTEN_RESULT)  # must not be counted for alice
        response = self.client.get(reverse("dashboard"))
        ctx = response.context
        self.assertEqual((ctx["total"], ctx["healthy"], ctx["rotten"]), (3, 2, 1))
        self.assertEqual(len(ctx["recent"]), 3)

        charts = ctx["chart_data"]
        self.assertEqual(charts["condition"]["values"], [2, 1])
        self.assertEqual(charts["categories"]["labels"], ["Apple", "Banana"])
        self.assertEqual(charts["categories"]["values"], [2, 1])
        self.assertEqual(len(charts["activity"]["labels"]), 30)
        self.assertEqual(sum(charts["activity"]["values"]), 3)
        self.assertEqual(charts["activity"]["values"][-1], 3)  # all created today
        self.assertContains(response, 'id="chart-data"')

    def test_recent_predictions_limited_to_five(self):
        for _ in range(7):
            self.make_prediction(self.alice)
        self.assertEqual(len(self.client.get(reverse("dashboard")).context["recent"]), 5)


class HomePageTests(MediaTestCase):
    def test_home_lists_produce_from_real_class_mapping(self):
        response = self.client.get(reverse("home"))
        self.assertEqual(response.status_code, 200)
        self.assertEqual(len(response.context["produce_types"]), 14)
        self.assertEqual(response.context["num_classes"], 28)
        for name in ("Apple", "Bellpepper", "Pomegranate", "Tomato"):
            self.assertContains(response, name)
