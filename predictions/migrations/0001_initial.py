import django.db.models.deletion
from django.conf import settings
from django.db import migrations, models

import predictions.models


class Migration(migrations.Migration):

    initial = True

    dependencies = [
        migrations.swappable_dependency(settings.AUTH_USER_MODEL),
    ]

    operations = [
        migrations.CreateModel(
            name="Prediction",
            fields=[
                ("id", models.BigAutoField(auto_created=True, primary_key=True, serialize=False, verbose_name="ID")),
                ("image", models.ImageField(max_length=255, upload_to=predictions.models.upload_path)),
                ("predicted_class", models.CharField(max_length=100)),
                ("produce", models.CharField(max_length=50)),
                ("condition", models.CharField(choices=[("Healthy", "Healthy"), ("Rotten", "Rotten")], max_length=10)),
                ("confidence", models.FloatField()),
                ("top_predictions", models.JSONField(default=list)),
                ("created_at", models.DateTimeField(auto_now_add=True)),
                ("user", models.ForeignKey(on_delete=django.db.models.deletion.CASCADE, related_name="predictions", to=settings.AUTH_USER_MODEL)),
            ],
            options={
                "ordering": ["-created_at"],
            },
        ),
        migrations.AddIndex(
            model_name="prediction",
            index=models.Index(fields=["user", "-created_at"], name="pred_user_created_idx"),
        ),
        migrations.AddIndex(
            model_name="prediction",
            index=models.Index(fields=["user", "condition"], name="pred_user_condition_idx"),
        ),
    ]
