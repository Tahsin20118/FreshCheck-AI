import os
from datetime import timedelta

from django.utils import timezone

from predictions.models import Prediction
from predictions.tests.base import MediaTestCase


class PredictionModelTests(MediaTestCase):
    def test_creation_stores_all_fields(self):
        user = self.make_user()
        p = self.make_prediction(user)
        p.refresh_from_db()
        self.assertEqual(p.user, user)
        self.assertEqual(p.predicted_class, "Apple__Healthy")
        self.assertEqual(p.produce, "Apple")
        self.assertEqual(p.condition, "Healthy")
        self.assertAlmostEqual(p.confidence, 0.97)
        self.assertEqual(len(p.top_predictions), 3)
        self.assertIsNotNone(p.created_at)
        self.assertTrue(p.is_healthy)
        self.assertAlmostEqual(p.confidence_percent, 97.0)

    def test_image_is_stored_per_user_with_random_name(self):
        user = self.make_user()
        p = self.make_prediction(user)
        self.assertTrue(p.image.name.startswith(f"uploads/user_{user.pk}/"))
        self.assertNotIn("apple", os.path.basename(p.image.name))  # original name not kept
        self.assertTrue(p.image.name.endswith(".jpg"))

    def test_default_ordering_is_newest_first(self):
        user = self.make_user()
        old = self.make_prediction(user)
        Prediction.objects.filter(pk=old.pk).update(created_at=timezone.now() - timedelta(days=2))
        new = self.make_prediction(user)
        self.assertEqual(list(Prediction.objects.filter(user=user)), [new, old])

    def test_history_is_scoped_to_user(self):
        alice, bob = self.make_user("alice"), self.make_user("bob")
        mine = self.make_prediction(alice)
        self.make_prediction(bob)
        self.assertEqual(list(Prediction.objects.filter(user=alice)), [mine])

    def test_top_predictions_display_has_labels_and_percentages(self):
        rows = self.make_prediction(self.make_user()).top_predictions_display
        self.assertEqual([r["label"] for r in rows],
                         ["Apple - Healthy", "Apple - Rotten", "Guava - Healthy"])
        self.assertEqual([r["condition"] for r in rows], ["Healthy", "Rotten", "Healthy"])
        self.assertAlmostEqual(rows[0]["percent"], 97.0)

    def test_low_confidence_flag(self):
        user = self.make_user()
        self.assertFalse(self.make_prediction(user, confidence=0.9).is_low_confidence)
        self.assertTrue(self.make_prediction(user, confidence=0.3).is_low_confidence)

    def test_deleting_prediction_removes_file_from_disk(self):
        p = self.make_prediction(self.make_user())
        path = p.image.path
        self.assertTrue(os.path.exists(path))
        p.delete()
        self.assertFalse(os.path.exists(path))

    def test_deleting_user_cascades_to_predictions(self):
        user = self.make_user()
        self.make_prediction(user)
        user.delete()
        self.assertEqual(Prediction.objects.count(), 0)
