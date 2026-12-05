"""
Prediction service: loads the trained ResNet50V2 model once per process and
turns an uploaded image into a structured prediction result.

Design notes
------------
* The model is loaded lazily on the first prediction - never at import time,
  during migrations or in ordinary management commands.
* ``class_names.json`` maps ``class name -> output index`` (it was produced
  from ``train_data.class_indices``).  It is inverted here and validated; the
  order of the JSON file is never trusted and names are never re-sorted.
* TensorFlow is imported only inside ``_load_model`` so everything else in
  this module (and its tests) works without TensorFlow installed.
"""
from __future__ import annotations

import json
import logging
import math
import threading
from pathlib import Path
from typing import Any, BinaryIO

import numpy as np

from .preprocessing import load_image, preprocess_image

logger = logging.getLogger(__name__)

HEALTHY = "Healthy"
ROTTEN = "Rotten"
VALID_CONDITIONS = (HEALTHY, ROTTEN)
CLASS_SEPARATOR = "__"
DEFAULT_NUM_CLASSES = 28
DEFAULT_TOP_K = 3


# --------------------------------------------------------------------------
# Errors (messages are safe to show to end users: no server paths)
# --------------------------------------------------------------------------
class PredictorError(Exception):
    """Base class for all prediction-service errors."""


class ModelNotFoundError(PredictorError):
    pass


class ModelLoadError(PredictorError):
    pass


class ClassMappingError(PredictorError):
    pass


class ModelOutputError(PredictorError):
    pass


class InferenceError(PredictorError):
    pass


# --------------------------------------------------------------------------
# Class mapping helpers
# --------------------------------------------------------------------------
def parse_class_name(class_name: str) -> tuple[str, str]:
    """
    Split e.g. ``"Apple__Healthy"`` into ``("Apple", "Healthy")``.

    Raises ClassMappingError if the name is not ``<Produce>__<Condition>``
    with a condition of Healthy or Rotten.
    """
    if not isinstance(class_name, str) or CLASS_SEPARATOR not in class_name:
        raise ClassMappingError(
            f"Class name '{class_name}' is not in the form '<Produce>{CLASS_SEPARATOR}<Condition>'."
        )
    produce, condition = class_name.rsplit(CLASS_SEPARATOR, 1)
    produce, condition = produce.strip(), condition.strip().capitalize()
    if not produce or condition not in VALID_CONDITIONS:
        raise ClassMappingError(
            f"Class name '{class_name}' must end with '{CLASS_SEPARATOR}Healthy' or "
            f"'{CLASS_SEPARATOR}Rotten'."
        )
    return produce, condition


def load_class_mapping(
    path: str | Path, expected_classes: int | None = DEFAULT_NUM_CLASSES
) -> dict[int, str]:
    """
    Read ``class_names.json`` (``{class_name: index}``) and return the reversed
    mapping ``{index: class_name}``.

    Validation: valid JSON object, string names, integer indices, exactly
    ``expected_classes`` entries, unique indices covering 0..N-1, and every
    name parseable into produce + Healthy/Rotten.
    """
    path = Path(path)
    if not path.is_file():
        raise ClassMappingError("The class mapping file (class_names.json) was not found.")
    try:
        with path.open("r", encoding="utf-8") as fh:
            raw = json.load(fh)
    except (OSError, json.JSONDecodeError, UnicodeDecodeError) as exc:
        raise ClassMappingError("The class mapping file is not valid JSON.") from exc

    if not isinstance(raw, dict) or not raw:
        raise ClassMappingError("The class mapping must be a JSON object of name -> index.")

    for name, index in raw.items():
        if not isinstance(name, str) or not name.strip():
            raise ClassMappingError("Class names in the mapping must be non-empty strings.")
        if isinstance(index, bool) or not isinstance(index, int):
            raise ClassMappingError(f"Index for class '{name}' must be an integer.")

    if expected_classes is not None and len(raw) != expected_classes:
        raise ClassMappingError(
            f"The class mapping has {len(raw)} classes but {expected_classes} were expected."
        )

    indices = list(raw.values())
    if len(set(indices)) != len(indices):
        raise ClassMappingError("The class mapping contains duplicate indices.")
    if set(indices) != set(range(len(raw))):
        raise ClassMappingError(
            f"Class indices must be exactly 0..{len(raw) - 1} with no gaps."
        )

    index_to_class = {index: name for name, index in raw.items()}
    for name in index_to_class.values():
        parse_class_name(name)  # raises ClassMappingError if malformed
    return index_to_class


def top_k_predictions(
    probabilities: np.ndarray, index_to_class: dict[int, str], k: int = DEFAULT_TOP_K
) -> list[dict[str, Any]]:
    """Return the ``k`` most probable classes as ``[{"class", "confidence"}]``."""
    probs = np.asarray(probabilities, dtype=np.float64).reshape(-1)
    order = np.argsort(-probs, kind="stable")[:k]
    return [
        {"class": index_to_class[int(i)], "confidence": float(probs[int(i)])}
        for i in order
    ]


# --------------------------------------------------------------------------
# Predictor
# --------------------------------------------------------------------------
# Process-wide cache so the 273 MB model is loaded only once per process.
_MODEL_CACHE: dict[str, Any] = {}
_LOAD_LOCK = threading.Lock()
_INFERENCE_LOCK = threading.Lock()


def clear_model_cache() -> None:
    """Forget cached models (used by tests)."""
    with _LOAD_LOCK:
        _MODEL_CACHE.clear()


class FruitQualityPredictor:
    """
    Usage::

        predictor = FruitQualityPredictor(model_path, class_names_path)
        result = predictor.predict(uploaded_image_file)

    ``model`` may be injected (any object with ``predict`` and
    ``output_shape``) which is how the automated tests avoid loading the
    real model.
    """

    def __init__(
        self,
        model_path: str | Path | None = None,
        class_names_path: str | Path | None = None,
        num_classes: int = DEFAULT_NUM_CLASSES,
        model: Any = None,
    ) -> None:
        if model_path is None or class_names_path is None:
            from django.conf import settings  # local import keeps module Django-free

            model_path = model_path or settings.MODEL_PATH
            class_names_path = class_names_path or settings.CLASS_NAMES_PATH
        self.model_path = Path(model_path)
        self.class_names_path = Path(class_names_path)
        self.num_classes = num_classes
        self._injected_model = model
        self._index_to_class: dict[int, str] | None = None

    # -- loading ----------------------------------------------------------
    @property
    def index_to_class(self) -> dict[int, str]:
        if self._index_to_class is None:
            self._index_to_class = load_class_mapping(self.class_names_path, self.num_classes)
        return self._index_to_class

    def _get_model(self) -> Any:
        if self._injected_model is not None:
            return self._injected_model
        key = str(self.model_path.resolve())
        model = _MODEL_CACHE.get(key)
        if model is not None:
            return model
        with _LOAD_LOCK:
            model = _MODEL_CACHE.get(key)
            if model is None:
                model = self._load_model()
                _MODEL_CACHE[key] = model
        return model

    def _load_model(self) -> Any:
        if not self.model_path.is_file():
            logger.error("Model file not found at %s", self.model_path)
            raise ModelNotFoundError(
                "The prediction model file (resnet_model.h5) was not found. "
                "Place it in the ml_model/ folder - see the README."
            )
        try:
            import tensorflow as tf  # imported lazily on purpose

            logger.info("Loading model from %s ...", self.model_path)
            # compile=False: inference only, avoids needing the AdamW optimizer state.
            model = tf.keras.models.load_model(str(self.model_path), compile=False)
        except ImportError as exc:
            logger.exception("TensorFlow is not installed")
            raise ModelLoadError(
                "TensorFlow is not installed. Run: pip install -r requirements.txt"
            ) from exc
        except Exception as exc:
            logger.exception("Failed to load the model")
            raise ModelLoadError(
                "The model file could not be loaded. It may be corrupted or saved with an "
                "incompatible TensorFlow/Keras version (expected TensorFlow 2.21 / Keras 3.13)."
            ) from exc
        self._validate_model_shape(model)
        logger.info("Model loaded.")
        return model

    def _validate_model_shape(self, model: Any) -> None:
        shape = getattr(model, "output_shape", None)
        if isinstance(shape, list):  # multi-output model
            raise ModelOutputError("The model has multiple outputs; one softmax output is expected.")
        if shape is not None and shape[-1] != self.num_classes:
            raise ModelOutputError(
                f"The model has {shape[-1]} output classes but {self.num_classes} were expected."
            )

    def warm_up(self) -> None:
        """Load the model and the mapping now (used by ``check_model``)."""
        _ = self.index_to_class
        self._get_model()

    # -- inference --------------------------------------------------------
    def predict_array(self, batch: np.ndarray) -> dict[str, Any]:
        """Run inference on a preprocessed batch of shape (1, 224, 224, 3)."""
        mapping = self.index_to_class  # validates the mapping first
        model = self._get_model()
        try:
            with _INFERENCE_LOCK:
                output = model.predict(batch, verbose=0)
            probabilities = np.asarray(output, dtype=np.float64)
        except PredictorError:
            raise
        except Exception as exc:
            logger.exception("Model inference failed")
            raise InferenceError("The model failed while analysing the image.") from exc

        if probabilities.ndim != 2 or probabilities.shape != (1, len(mapping)):
            raise ModelOutputError(
                f"Unexpected model output shape {probabilities.shape}; "
                f"expected (1, {len(mapping)})."
            )
        probabilities = probabilities[0]
        if not np.all(np.isfinite(probabilities)) or not math.isclose(
            float(probabilities.sum()), 1.0, abs_tol=1e-3
        ):
            raise ModelOutputError("The model output is not a valid probability distribution.")

        top = top_k_predictions(probabilities, mapping, DEFAULT_TOP_K)
        best = top[0]
        produce, condition = parse_class_name(best["class"])
        return {
            "predicted_class": best["class"],
            "produce": produce,
            "condition": condition,
            "confidence": best["confidence"],
            "top_predictions": top,
        }

    def predict(self, uploaded_image: BinaryIO) -> dict[str, Any]:
        """Predict from an (already validated) uploaded image file object."""
        image = load_image(uploaded_image)
        return self.predict_array(preprocess_image(image))


# --------------------------------------------------------------------------
# Shared instance used by the views
# --------------------------------------------------------------------------
_PREDICTOR: FruitQualityPredictor | None = None


def get_predictor() -> FruitQualityPredictor:
    """Return the process-wide predictor (model still loads lazily)."""
    global _PREDICTOR
    if _PREDICTOR is None:
        _PREDICTOR = FruitQualityPredictor()
    return _PREDICTOR
