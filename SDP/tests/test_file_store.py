import tempfile
import threading
import unittest
from datetime import timedelta
from pathlib import Path

import cv2
import numpy as np

from app.infrastructure.file_store import FileImageStore
from tests.fakes import T0

THREADS = 8
WRITES_PER_THREAD = 25


class FileImageStoreTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.store = FileImageStore(self.root / "received", self.root / "results")

    def test_concurrent_saves_for_the_same_camera_do_not_collide(self):
        # Regressão: o arquivo temporário da "última imagem" usava só o PID e colidia entre threads.
        errors = []
        barrier = threading.Barrier(THREADS)

        def work(worker):
            barrier.wait()
            for n in range(WRITES_PER_THREAD):
                at = T0 + timedelta(microseconds=worker * WRITES_PER_THREAD + n)
                try:
                    self.store.save_received(b"x" * 50_000, "cam-01", ".jpg", at)
                except OSError as exc:
                    errors.append(exc)

        threads = [threading.Thread(target=work, args=(i,)) for i in range(THREADS)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()

        directory = self.root / "received" / "cam-01"
        self.assertEqual(errors, [])
        self.assertEqual(len(list(directory.glob("2026*.jpg"))), THREADS * WRITES_PER_THREAD)
        self.assertEqual(list(directory.glob("*.tmp*")), [])
        self.assertEqual((directory / "ultima_imagem.jpg").read_bytes(), b"x" * 50_000)

    def test_annotated_history_and_latest_have_the_same_encoded_bytes(self):
        image = np.zeros((40, 60, 3), dtype=np.uint8)
        cv2.rectangle(image, (5, 5), (30, 30), (0, 158, 115), 2)
        path = self.store.save_annotated(image, "cam-01", T0)
        latest = path.parent / "ultima_deteccao.jpg"
        ok, expected = cv2.imencode(".jpg", image)
        self.assertTrue(ok)
        self.assertEqual(path.read_bytes(), expected.tobytes())
        self.assertEqual(latest.read_bytes(), expected.tobytes())


if __name__ == "__main__":
    unittest.main()
