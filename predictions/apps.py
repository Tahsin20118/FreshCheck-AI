from django.apps import AppConfig


class PredictionsConfig(AppConfig):
    default_auto_field = "django.db.models.BigAutoField"
    name = "predictions"
    # NOTE: the ML model is deliberately NOT loaded here. It loads lazily on the
    # first prediction so migrations and management commands stay fast.
