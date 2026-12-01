"""Testa scripts/download_weights.py com uma biblioteca `ultralytics` SUBSTITUTA (sem rede e sem baixar pesos reais)."""
import importlib.util
import os
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

SCRIPT = Path(__file__).resolve().parent.parent / "scripts" / "download_weights.py"
spec = importlib.util.spec_from_file_location("download_weights", SCRIPT)
download_weights = importlib.util.module_from_spec(spec)
spec.loader.exec_module(download_weights)


class DownloadWeightsTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        (self.root / "execucao").mkdir()
        (self.root / "cache").mkdir()
        previous = os.getcwd()
        os.chdir(self.root / "execucao")
        self.addCleanup(os.chdir, previous)
        self.models = self.root / "models"
        patcher = mock.patch.object(download_weights, "MODELS_DIR", self.models)
        patcher.start()
        self.addCleanup(patcher.stop)

    def run_script(self, download_into: Path | None):
        def fake_yolo(name):
            if download_into is not None:
                (download_into / name).write_bytes(b"pesos-baixados")

        library = types.ModuleType("ultralytics")
        library.YOLO = fake_yolo
        utils = types.ModuleType("ultralytics.utils")
        utils.SETTINGS = {"weights_dir": str(self.root / "cache")}
        with mock.patch.dict(sys.modules, {"ultralytics": library, "ultralytics.utils": utils}):
            download_weights.main()

    def test_download_in_working_dir_is_moved_without_leaving_a_stray_copy(self):
        self.run_script(download_into=self.root / "execucao")
        self.assertEqual((self.models / "yolo11n.pt").read_bytes(), b"pesos-baixados")
        self.assertFalse((self.root / "execucao" / "yolo11n.pt").exists())

    def test_weights_from_the_ultralytics_cache_are_copied_and_kept(self):
        self.run_script(download_into=self.root / "cache")
        self.assertEqual((self.models / "yolo11n.pt").read_bytes(), b"pesos-baixados")
        self.assertTrue((self.root / "cache" / "yolo11n.pt").exists())

    def test_existing_target_is_left_alone(self):
        self.models.mkdir()
        (self.models / "yolo11n.pt").write_bytes(b"originais")
        self.run_script(download_into=self.root / "execucao")
        self.assertEqual((self.models / "yolo11n.pt").read_bytes(), b"originais")

    def test_exits_with_message_when_download_is_not_found(self):
        with self.assertRaisesRegex(SystemExit, "não foi localizado"):
            self.run_script(download_into=None)


if __name__ == "__main__":
    unittest.main()
