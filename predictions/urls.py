from django.urls import path

from . import views

app_name = "predictions"

urlpatterns = [
    path("analyze/", views.upload, name="upload"),
    path("history/", views.history, name="history"),
    path("history/<int:pk>/", views.detail, name="detail"),
    path("history/<int:pk>/delete/", views.delete, name="delete"),
    path("history/<int:pk>/image/", views.prediction_image, name="image"),
]
