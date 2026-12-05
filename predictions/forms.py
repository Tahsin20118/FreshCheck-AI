from django import forms
from django.conf import settings

from .services.preprocessing import ALLOWED_EXTENSIONS, ImageValidationError, validate_image_file


class ImageUploadForm(forms.Form):
    image = forms.FileField(
        widget=forms.FileInput(
            attrs={
                "accept": ",".join(ALLOWED_EXTENSIONS) + ",image/jpeg,image/png,image/webp",
                "class": "d-none",
            }
        ),
        error_messages={"required": "Please choose an image to analyse."},
    )

    def clean_image(self):
        uploaded = self.cleaned_data["image"]
        try:
            validate_image_file(
                uploaded, uploaded.name, uploaded.size, settings.MAX_UPLOAD_SIZE_BYTES
            )
        except ImageValidationError as exc:
            raise forms.ValidationError(str(exc))
        return uploaded
