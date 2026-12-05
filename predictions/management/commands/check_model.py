"""
Verify the model installation:

    python manage.py check_model
    python manage.py check_model --image path/to/apple.jpg
"""
import numpy as np
from django.core.management.base import BaseCommand, CommandError

from predictions.services.predictor import FruitQualityPredictor, PredictorError
from predictions.services.preprocessing import IMAGE_SIZE


class Command(BaseCommand):
    help = "Load the class mapping and trained model, then run a test prediction."

    def add_arguments(self, parser):
        parser.add_argument("--image", help="Optional image file to classify.")

    def handle(self, *args, **options):
        predictor = FruitQualityPredictor()
        try:
            self.stdout.write(f"Class mapping: {predictor.class_names_path}")
            mapping = predictor.index_to_class
            self.stdout.write(self.style.SUCCESS(f"  OK - {len(mapping)} classes, indices 0-{len(mapping) - 1}"))

            self.stdout.write(f"Model: {predictor.model_path}")
            self.stdout.write("  Loading (this can take a while for a ~273 MB file)...")
            predictor.warm_up()
            self.stdout.write(self.style.SUCCESS("  OK - model loaded, output size matches the mapping"))

            if options["image"]:
                with open(options["image"], "rb") as fh:
                    result = predictor.predict(fh)
            else:
                dummy = np.zeros((1, *IMAGE_SIZE, 3), dtype=np.float32)
                result = predictor.predict_array(dummy)
                self.stdout.write("  (blank test image - the result itself is meaningless)")
        except PredictorError as exc:
            raise CommandError(str(exc))
        except OSError as exc:
            raise CommandError(f"Could not read the image: {exc}")

        self.stdout.write(self.style.SUCCESS("Prediction pipeline works."))
        self.stdout.write(f"  Predicted: {result['predicted_class']} ({result['confidence']:.1%})")
        for item in result["top_predictions"]:
            self.stdout.write(f"    {item['class']:<24} {item['confidence']:.1%}")
