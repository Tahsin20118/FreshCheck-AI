import logging
import mimetypes
from datetime import timedelta

from django.conf import settings
from django.contrib import messages
from django.contrib.auth.decorators import login_required
from django.core.paginator import Paginator
from django.db.models import Count, Q
from django.db.models.functions import TruncDate
from django.http import FileResponse, Http404
from django.shortcuts import get_object_or_404, redirect, render
from django.utils import timezone
from django.views.decorators.http import require_POST

from .forms import ImageUploadForm
from .models import Prediction
from .services.predictor import (
    PredictorError,
    get_predictor,
    load_class_mapping,
    parse_class_name,
)
from .services.preprocessing import ImageValidationError

logger = logging.getLogger(__name__)

ACTIVITY_DAYS = 30
HISTORY_PAGE_SIZE = 12


# --------------------------------------------------------------------------
# Public
# --------------------------------------------------------------------------
def home(request):
    """Landing page. Supported produce is read from the real class mapping."""
    try:
        mapping = load_class_mapping(settings.CLASS_NAMES_PATH, settings.NUM_CLASSES)
        produce_types = sorted({parse_class_name(name)[0] for name in mapping.values()})
        num_classes = len(mapping)
    except PredictorError:
        logger.warning("Could not read the class mapping for the home page.")
        produce_types, num_classes = [], settings.NUM_CLASSES
    return render(request, "home.html", {
        "produce_types": produce_types,
        "num_classes": num_classes,
    })


# --------------------------------------------------------------------------
# Dashboard (all numbers come from the database)
# --------------------------------------------------------------------------
@login_required
def dashboard(request):
    qs = Prediction.objects.filter(user=request.user)
    counts = qs.aggregate(
        total=Count("id"),
        healthy=Count("id", filter=Q(condition=Prediction.HEALTHY)),
        rotten=Count("id", filter=Q(condition=Prediction.ROTTEN)),
    )

    # Activity over the last N days (days with no predictions are shown as 0).
    today = timezone.localdate()
    start = today - timedelta(days=ACTIVITY_DAYS - 1)
    per_day = {
        row["day"]: row["n"]
        for row in qs.filter(created_at__date__gte=start)
        .annotate(day=TruncDate("created_at"))
        .values("day")
        .annotate(n=Count("id"))
    }
    days = [start + timedelta(days=i) for i in range(ACTIVITY_DAYS)]

    categories = list(
        qs.values("produce").annotate(n=Count("id")).order_by("-n", "produce")[:8]
    )

    chart_data = {
        "condition": {
            "labels": ["Healthy", "Rotten"],
            "values": [counts["healthy"], counts["rotten"]],
        },
        "activity": {
            "labels": [d.strftime("%b %d") for d in days],
            "values": [per_day.get(d, 0) for d in days],
        },
        "categories": {
            "labels": [row["produce"] for row in categories],
            "values": [row["n"] for row in categories],
        },
    }
    return render(request, "dashboard.html", {
        "total": counts["total"],
        "healthy": counts["healthy"],
        "rotten": counts["rotten"],
        "recent": qs[:5],
        "chart_data": chart_data,
        "activity_days": ACTIVITY_DAYS,
    })


# --------------------------------------------------------------------------
# Prediction
# --------------------------------------------------------------------------
@login_required
def upload(request):
    if request.method == "POST":
        form = ImageUploadForm(request.POST, request.FILES)
    else:
        form = ImageUploadForm()
    if request.method == "POST" and form.is_valid():
        uploaded = form.cleaned_data["image"]
        try:
            result = get_predictor().predict(uploaded)
        except ImageValidationError as exc:
            form.add_error("image", str(exc))
        except PredictorError as exc:
            # Predictor messages are written to be user-safe (no server paths).
            logger.error("Prediction failed: %s", exc)
            messages.error(request, f"Analysis failed: {exc}")
        else:
            prediction = Prediction.objects.create(
                user=request.user,
                image=uploaded,
                predicted_class=result["predicted_class"],
                produce=result["produce"],
                condition=result["condition"],
                confidence=result["confidence"],
                top_predictions=result["top_predictions"],
            )
            messages.success(request, "Analysis complete.")
            return redirect("predictions:detail", pk=prediction.pk)
    return render(request, "predictions/upload.html", {
        "form": form,
        "max_upload_mb": int(settings.MAX_UPLOAD_SIZE_MB),
    })


@login_required
def detail(request, pk):
    prediction = get_object_or_404(Prediction, pk=pk, user=request.user)
    return render(request, "predictions/detail.html", {"prediction": prediction})


# --------------------------------------------------------------------------
# History
# --------------------------------------------------------------------------
@login_required
def history(request):
    qs = Prediction.objects.filter(user=request.user)
    condition = request.GET.get("condition", "")
    if condition in (Prediction.HEALTHY, Prediction.ROTTEN):
        qs = qs.filter(condition=condition)
    else:
        condition = ""
    page = Paginator(qs, HISTORY_PAGE_SIZE).get_page(request.GET.get("page"))
    return render(request, "predictions/history.html", {
        "page_obj": page,
        "condition": condition,
    })


@login_required
@require_POST
def delete(request, pk):
    prediction = get_object_or_404(Prediction, pk=pk, user=request.user)
    prediction.delete()  # the post_delete signal also removes the image file
    messages.success(request, "Prediction deleted.")
    return redirect("predictions:history")


@login_required
def prediction_image(request, pk):
    """
    Serve an uploaded image only to its owner. Uploads are not exposed through
    a public MEDIA_URL, so manipulating URLs cannot reveal other users' files.
    """
    prediction = get_object_or_404(Prediction, pk=pk, user=request.user)
    try:
        file_handle = prediction.image.open("rb")
    except (FileNotFoundError, ValueError):
        raise Http404("Image not found.")
    content_type = mimetypes.guess_type(prediction.image.name)[0] or "application/octet-stream"
    response = FileResponse(file_handle, content_type=content_type)
    response["Cache-Control"] = "private, max-age=3600"
    return response
