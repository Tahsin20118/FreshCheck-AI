from django.contrib import admin
from django.urls import include, path

from predictions import views as prediction_views

urlpatterns = [
    path("", prediction_views.home, name="home"),
    path("dashboard/", prediction_views.dashboard, name="dashboard"),
    path("accounts/", include("accounts.urls")),
    path("predictions/", include("predictions.urls")),
    path("admin/", admin.site.urls),
]
