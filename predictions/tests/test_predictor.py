import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from predictions.services import predictor as pr
from predictions.tests.helpers import make_image_file

REAL_MAPPING = Path(__file__).resolve().parents[2] / "ml_model" / "class_names.json"


class FakeModel:
    """Stands in for the Keras model so tests never load the 273 MB file."""

    def __init__(self, probs, output_classes=28):
        self._probs = np.asarray(probs, dtype=np.float64)
        self.output_shape = (None, output_classes)
        self.received = None

    def predict(self, batch, verbose=0):
        self.received = batch
        return self._probs.reshape(1, -1)


def one_hot(index, n=28, p=0.9):
    probs = np.full(n, (1 - p) / (n - 1))
    probs[index] = p
    return probs


def write_mapping(tmpdir, mapping):
    path = Path(tmpdir) / "class_names.json"
    path.write_text(json.dumps(mapping), encoding="utf-8")
    return path


class ClassMappingTests(unittest.TestCase):
    def test_real_mapping_loads_and_is_reversed_correctly(self):
        raw = json.loads(REAL_MAPPING.read_text())
        mapping = pr.load_class_mapping(REAL_MAPPING)
        self.assertEqual(len(mapping), 28)
        self.assertEqual(sorted(mapping), list(range(28)))
        for name, index in raw.items():  # name -> index reversed to index -> name
            self.assertEqual(mapping[index], name)
        self.assertEqual(mapping[0], "Apple__Healthy")
        self.assertEqual(mapping[27], "Tomato__Rotten")

    def test_mapping_is_not_assumed_to_follow_json_order(self):
        with tempfile.TemporaryDirectory() as d:
            # JSON order deliberately differs from index order
            shuffled = {"B__Rotten": 1, "A__Healthy": 0}
            mapping = pr.load_class_mapping(write_mapping(d, shuffled), expected_classes=2)
            self.assertEqual(mapping, {0: "A__Healthy", 1: "B__Rotten"})

    def test_wrong_class_count_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            with self.assertRaises(pr.ClassMappingError):
                pr.load_class_mapping(write_mapping(d, {"A__Healthy": 0, "A__Rotten": 1}))

    def test_duplicate_indices_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            with self.assertRaises(pr.ClassMappingError):
                pr.load_class_mapping(
                    write_mapping(d, {"A__Healthy": 0, "A__Rotten": 0}), expected_classes=2
                )

    def test_gaps_in_indices_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            with self.assertRaises(pr.ClassMappingError):
                pr.load_class_mapping(
                    write_mapping(d, {"A__Healthy": 0, "A__Rotten": 5}), expected_classes=2
                )

    def test_non_integer_and_malformed_entries_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            for bad in ({"A__Healthy": "0", "A__Rotten": 1}, {"A__Healthy": 0, "Nope": 1}, [1, 2], {}):
                with self.assertRaises(pr.ClassMappingError, msg=str(bad)):
                    pr.load_class_mapping(write_mapping(d, bad), expected_classes=2)

    def test_missing_and_invalid_json_file(self):
        with tempfile.TemporaryDirectory() as d:
            with self.assertRaises(pr.ClassMappingError):
                pr.load_class_mapping(Path(d) / "missing.json")
            broken = Path(d) / "broken.json"
            broken.write_text("{not json")
            with self.assertRaises(pr.ClassMappingError):
                pr.load_class_mapping(broken)

    def test_parse_class_name(self):
        self.assertEqual(pr.parse_class_name("Apple__Healthy"), ("Apple", "Healthy"))
        self.assertEqual(pr.parse_class_name("Bellpepper__Rotten"), ("Bellpepper", "Rotten"))
        for bad in ("Apple", "Apple__Fresh", "__Healthy", "Apple_Healthy"):
            with self.assertRaises(pr.ClassMappingError, msg=bad):
                pr.parse_class_name(bad)

    def test_every_real_class_has_a_condition(self):
        for name in pr.load_class_mapping(REAL_MAPPING).values():
            self.assertIn(pr.parse_class_name(name)[1], ("Healthy", "Rotten"))


class TopKTests(unittest.TestCase):
    def test_top3_sorted_descending_with_correct_names(self):
        mapping = pr.load_class_mapping(REAL_MAPPING)
        probs = np.zeros(28)
        probs[5], probs[20], probs[2], probs[9] = 0.6, 0.25, 0.1, 0.05
        top = pr.top_k_predictions(probs, mapping, 3)
        self.assertEqual([t["class"] for t in top],
                         [mapping[5], mapping[20], mapping[2]])
        self.assertEqual([t["confidence"] for t in top], [0.6, 0.25, 0.1])


class PredictorTests(unittest.TestCase):
    def make(self, model):
        return pr.FruitQualityPredictor(
            model_path="unused.h5", class_names_path=REAL_MAPPING, model=model
        )

    def test_predict_returns_expected_structure(self):
        model = FakeModel(one_hot(13, p=0.8))  # Guava__Rotten
        result = self.make(model).predict(make_image_file())
        self.assertEqual(result["predicted_class"], "Guava__Rotten")
        self.assertEqual(result["produce"], "Guava")
        self.assertEqual(result["condition"], "Rotten")
        self.assertAlmostEqual(result["confidence"], 0.8)
        self.assertEqual(len(result["top_predictions"]), 3)
        self.assertEqual(result["top_predictions"][0]["class"], "Guava__Rotten")
        self.assertGreaterEqual(result["top_predictions"][0]["confidence"],
                                result["top_predictions"][1]["confidence"])

    def test_model_receives_correctly_preprocessed_batch(self):
        model = FakeModel(one_hot(0))
        self.make(model).predict(make_image_file())
        self.assertEqual(model.received.shape, (1, 224, 224, 3))
        self.assertLessEqual(float(model.received.max()), 1.0)
        self.assertGreaterEqual(float(model.received.min()), 0.0)

    def test_healthy_condition_extraction(self):
        result = self.make(FakeModel(one_hot(0))).predict(make_image_file())
        self.assertEqual((result["produce"], result["condition"]), ("Apple", "Healthy"))

    def test_wrong_output_dimensions_rejected(self):
        model = FakeModel(np.full(10, 0.1), output_classes=28)
        with self.assertRaises(pr.ModelOutputError):
            self.make(model).predict(make_image_file())

    def test_model_with_wrong_class_count_rejected(self):
        with self.assertRaises(pr.ModelOutputError):
            self.make(FakeModel(np.full(10, 0.1), output_classes=10))._validate_model_shape(
                FakeModel(np.full(10, 0.1), output_classes=10)
            )

    def test_non_probability_output_rejected(self):
        with self.assertRaises(pr.ModelOutputError):
            self.make(FakeModel(np.full(28, 0.5))).predict(make_image_file())  # sums to 14
        bad = np.full(28, 1 / 28)
        bad[3] = np.nan
        with self.assertRaises(pr.ModelOutputError):
            self.make(FakeModel(bad)).predict(make_image_file())

    def test_inference_exception_is_wrapped(self):
        class Boom(FakeModel):
            def predict(self, batch, verbose=0):
                raise RuntimeError("secret internal path /srv/x")

        with self.assertRaises(pr.InferenceError) as ctx:
            self.make(Boom(one_hot(0))).predict(make_image_file())
        self.assertNotIn("/srv/x", str(ctx.exception))

    def test_missing_model_file_gives_clear_error_without_paths(self):
        pr.clear_model_cache()
        p = pr.FruitQualityPredictor(model_path="/nonexistent/dir/resnet_model.h5",
                                     class_names_path=REAL_MAPPING)
        with self.assertRaises(pr.ModelNotFoundError) as ctx:
            p.predict(make_image_file())
        self.assertNotIn("/nonexistent", str(ctx.exception))

    def test_corrupted_model_file_gives_load_error(self):
        pr.clear_model_cache()
        with tempfile.TemporaryDirectory() as d:
            bad = Path(d) / "resnet_model.h5"
            bad.write_bytes(b"not a real model")
            p = pr.FruitQualityPredictor(model_path=bad, class_names_path=REAL_MAPPING)
            with self.assertRaises(pr.ModelLoadError):
                p.predict(make_image_file())

    def test_invalid_class_mapping_surfaces_as_error(self):
        with tempfile.TemporaryDirectory() as d:
            p = pr.FruitQualityPredictor(
                model_path="unused.h5",
                class_names_path=write_mapping(d, {"A__Healthy": 0}),
                model=FakeModel(one_hot(0)),
            )
            with self.assertRaises(pr.ClassMappingError):
                p.predict(make_image_file())

    def test_model_is_loaded_only_once_per_process(self):
        pr.clear_model_cache()
        loads = []

        class CountingPredictor(pr.FruitQualityPredictor):
            def _load_model(self):
                loads.append(1)
                return FakeModel(one_hot(0))

        with tempfile.TemporaryDirectory() as d:
            model_file = Path(d) / "m.h5"
            model_file.write_bytes(b"x")
            for _ in range(3):  # separate predictor instances, same model path
                CountingPredictor(model_file, REAL_MAPPING).predict(make_image_file())
        self.assertEqual(len(loads), 1)
        pr.clear_model_cache()

    def test_importing_predictor_does_not_import_tensorflow(self):
        # Checked in a fresh interpreter: other tests (or the real model test) may
        # legitimately import TensorFlow into *this* process.
        import subprocess
        import sys

        root = Path(__file__).resolve().parents[2]
        code = (
            "import sys; import predictions.services.predictor; "
            "sys.exit(1 if 'tensorflow' in sys.modules else 0)"
        )
        proc = subprocess.run([sys.executable, "-c", code], cwd=root)
        self.assertEqual(proc.returncode, 0, "predictor.py must import TensorFlow lazily")


if __name__ == "__main__":
    unittest.main()
