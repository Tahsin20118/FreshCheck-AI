import os
import uuid

from django.conf import settings
from django.db import models
from django.db.models.signals import post_delete
from django.dispatch import receiver

from .services.predictor import ClassMappingError, parse_class_name


def upload_path(instance, filename):
    """Store uploads under a per-user folder with a random, unguessable name."""
    ext = os.path.splitext(filename)[1].lower()
    return f"uploads/user_{instance.user_id}/{uuid.uuid4().hex}{ext}"


class Prediction(models.Model):
    HEALTHY = "Healthy"
    ROTTEN = "Rotten"
    CONDITION_CHOICES = [(HEALTHY, "Healthy"), (ROTTEN, "Rotten")]

    user = models.ForeignKey(
        settings.AUTH_USER_MODEL, on_delete=models.CASCADE, related_name="predictions"
    )
    image = models.ImageField(upload_to=upload_path, max_length=255)
    predicted_class = models.CharField(max_length=100)  # e.g. "Apple__Healthy"
    produce = models.CharField(max_length=50)  # e.g. "Apple"
    condition = models.CharField(max_length=10, choices=CONDITION_CHOICES)
    confidence = models.FloatField()  # 0.0 - 1.0
    top_predictions = models.JSONField(default=list)  # [{"class": ..., "confidence": ...}]
    created_at = models.DateTimeField(auto_now_add=True)

    class Meta:
        ordering = ["-created_at"]
        indexes = [
            models.Index(fields=["user", "-created_at"], name="pred_user_created_idx"),
            models.Index(fields=["user", "condition"], name="pred_user_condition_idx"),
        ]

    def __str__(self):
        return f"{self.predicted_class} ({self.confidence:.1%}) - {self.user}"

    @property
    def is_healthy(self):
        return self.condition == self.HEALTHY

    @property
    def confidence_percent(self):
        return self.confidence * 100

    @property
    def is_low_confidence(self):
        return self.confidence < settings.LOW_CONFIDENCE_THRESHOLD

    @property
    def top_predictions_display(self):
        """Top predictions enriched with label, condition and percentage for templates."""
        rows = []
        for item in self.top_predictions or []:
            try:
                produce, condition = parse_class_name(item["class"])
                label = f"{produce} - {condition}"
            except (ClassMappingError, KeyError, TypeError):
                condition, label = "", str(item.get("class", "Unknown"))
            rows.append({
                "label": label,
                "condition": condition,
                "percent": float(item.get("confidence", 0)) * 100,
            })
        return rows


@receiver(post_delete, sender=Prediction)
def delete_image_file(sender, instance, **kwargs):
    """Remove the uploaded file from disk when its record is deleted."""
    if instance.image:
        instance.image.delete(save=False)
