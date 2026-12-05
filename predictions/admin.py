from django.contrib import admin

from .models import Prediction


@admin.register(Prediction)
class PredictionAdmin(admin.ModelAdmin):
    list_display = ("id", "user", "predicted_class", "condition", "confidence", "created_at")
    list_filter = ("condition", "produce", "created_at")
    search_fields = ("user__username", "predicted_class")
    readonly_fields = ("created_at",)
