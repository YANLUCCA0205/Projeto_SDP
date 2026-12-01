"""Testes do adaptador YoloDetector com uma biblioteca `ultralytics` SUBSTITUTA (dublê de teste).

Validam a lógica do adaptador (carga, filtro de classes, opções de predição, conversão de resultados e mensagens de
erro). Eles NÃO exercitam o YOLO real: isso é feito por tests/test_yolo_integration.py, que exige pesos e a biblioteca.
"""
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

from app.domain.detection import BoundingBox, Detection
from app.infrastructure.yolo_detector import YoloDetector

NAMES = {0: "cafe", 1: "arroz", 2: "person"}
BLANK = np.zeros((10, 10, 3), dtype=np.uint8)


class FakeTensor:
    def __init__(self, values):
        self._values = values

    def tolist(self):
        return self._values


class FakeModel:
    names = NAMES

    def __init__(self, xyxy=(), conf=(), cls=()):
        self.predict_calls = []
        boxes = types.SimpleNamespace(xyxy=FakeTensor(list(xyxy)), conf=FakeTensor(list(conf)), cls=FakeTensor(list(cls)))
        self._results = [types.SimpleNamespace(boxes=boxes)]

    def predict(self, image, **options):
        self.predict_calls.append(options)
        return self._results


class YoloDetectorTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.directory = Path(tmp.name)
        self.weights = self.directory / "best.pt"
        self.weights.write_bytes(b"pesos")

    def detector(self, model=None, **options):
        model = model or FakeModel()
        fake_library = types.ModuleType("ultralytics")
        fake_library.YOLO = mock.Mock(return_value=model)
        patcher = mock.patch.dict(sys.modules, {"ultralytics": fake_library})
        patcher.start()
        self.addCleanup(patcher.stop)
        detector = YoloDetector(self.weights, confidence=0.25, imgsz=640, **options)
        detector.load()
        return detector, model

    def test_load_exposes_model_class_names(self):
        detector, _ = self.detector()
        self.assertTrue(detector.is_available)
        self.assertIsNone(detector.load_error)
        self.assertEqual(detector.class_names, frozenset(NAMES.values()))

    def test_class_filter_restricts_names_and_is_forwarded_to_predict(self):
        detector, model = self.detector(class_ids=[2, 9])  # 9 não existe no modelo e é ignorado
        self.assertEqual(detector.class_names, frozenset({"person"}))
        detector.detect(BLANK)
        self.assertEqual(model.predict_calls[0]["classes"], [2, 9])

    def test_predict_options_include_device_only_when_configured(self):
        detector, model = self.detector()
        detector.detect(BLANK)
        self.assertEqual(model.predict_calls[0], {"conf": 0.25, "imgsz": 640, "verbose": False})
        detector, model = self.detector(device="cpu")
        detector.detect(BLANK)
        self.assertEqual(model.predict_calls[0]["device"], "cpu")

    def test_detect_converts_results_rounding_confidence_and_coordinates(self):
        model = FakeModel(xyxy=[[10.123, 20.456, 30.789, 40.0]], conf=[0.912345], cls=[1.0])
        detector, _ = self.detector(model)
        self.assertEqual(
            detector.detect(BLANK),
            [Detection(1, "arroz", 0.9123, BoundingBox(10.12, 20.46, 30.79, 40.0))],
        )

    def test_detect_without_boxes_returns_empty_list(self):
        detector, _ = self.detector()
        self.assertEqual(detector.detect(BLANK), [])

    def test_missing_weights_report_only_the_file_name_but_log_the_full_path(self):
        missing = self.directory / "subpasta" / "ausente.pt"
        detector = YoloDetector(missing, confidence=0.25, imgsz=640)
        with self.assertLogs("app.infrastructure.yolo_detector", level="WARNING") as logs:
            detector.load()
        self.assertFalse(detector.is_available)
        self.assertEqual(detector.load_error, "Arquivo de pesos não encontrado: ausente.pt")
        self.assertNotIn(str(self.directory), detector.load_error)
        self.assertIn(str(missing), logs.output[0])

    def test_load_failure_hides_internal_details_from_the_status_but_logs_them(self):
        fake_library = types.ModuleType("ultralytics")
        fake_library.YOLO = mock.Mock(side_effect=RuntimeError(f"corrompido em {self.directory}"))
        with mock.patch.dict(sys.modules, {"ultralytics": fake_library}):
            detector = YoloDetector(self.weights, confidence=0.25, imgsz=640)
            with self.assertLogs("app.infrastructure.yolo_detector", level="ERROR") as logs:
                detector.load()
        self.assertFalse(detector.is_available)
        self.assertEqual(detector.class_names, frozenset())
        self.assertIn("best.pt", detector.load_error)
        self.assertNotIn(str(self.directory), detector.load_error)
        self.assertIn("corrompido", "\n".join(logs.output))


if __name__ == "__main__":
    unittest.main()
