import unittest
from unittest import mock

import cv2
import numpy as np

from app.infrastructure.opencv_codec import MAX_PIXELS, OpenCvCodec, image_dimensions
from tests.fakes import jpeg_header, png_header

WIDTH, HEIGHT = 64, 48


def encode(extension: str, *params: int) -> bytes:
    pixels = (np.arange(HEIGHT * WIDTH * 3) % 251).astype(np.uint8).reshape(HEIGHT, WIDTH, 3)
    ok, buffer = cv2.imencode(extension, pixels, list(params))
    assert ok
    return buffer.tobytes()


class ImageDimensionsTest(unittest.TestCase):
    def test_reads_dimensions_of_real_jpeg_and_png(self):
        self.assertEqual(image_dimensions(encode(".jpg")), (WIDTH, HEIGHT))
        self.assertEqual(image_dimensions(encode(".png")), (WIDTH, HEIGHT))

    def test_reads_dimensions_of_progressive_jpeg(self):
        self.assertEqual(image_dimensions(encode(".jpg", cv2.IMWRITE_JPEG_PROGRESSIVE, 1)), (WIDTH, HEIGHT))

    def test_reads_declared_dimensions_from_forged_headers(self):
        self.assertEqual(image_dimensions(png_header(100_000, 70_000)), (100_000, 70_000))
        self.assertEqual(image_dimensions(jpeg_header(65_535, 65_000)), (65_535, 65_000))

    def test_returns_none_for_other_formats_and_broken_data(self):
        self.assertIsNone(image_dimensions(encode(".bmp")))
        self.assertIsNone(image_dimensions(b""))
        self.assertIsNone(image_dimensions(b"nao sou imagem"))
        self.assertIsNone(image_dimensions(png_header(10, 10)[:20]))  # PNG truncado no IHDR
        self.assertIsNone(image_dimensions(b"\xff\xd8"))  # JPEG sem nenhum marcador
        jpeg = jpeg_header(10, 10)
        sof_start = jpeg.index(b"\xff\xc0")
        self.assertIsNone(image_dimensions(jpeg[: sof_start + 7]))  # cortado no meio do campo de dimensões
        self.assertEqual(image_dimensions(jpeg[:-5]), (10, 10))  # cortado depois das dimensões: ainda legível

    def test_malformed_jpeg_markers_do_not_loop_forever(self):
        zero_length_segments = b"\xff\xd8" + b"\xff\xe0\x00\x00" * 50
        self.assertIsNone(image_dimensions(zero_length_segments))
        self.assertIsNone(image_dimensions(b"\xff\xd8" + b"\x00" * 20))  # sem 0xFF onde se espera marcador


class OpenCvCodecDecodeTest(unittest.TestCase):
    def test_decodes_valid_images_as_three_channel_bgr(self):
        codec = OpenCvCodec()
        for extension in (".jpg", ".png"):
            with self.subTest(extension=extension):
                decoded = codec.decode(encode(extension))
                self.assertEqual(decoded.shape, (HEIGHT, WIDTH, 3))

    def test_png_roundtrip_is_lossless(self):
        decoded = OpenCvCodec().decode(encode(".png"))
        expected = (np.arange(HEIGHT * WIDTH * 3) % 251).astype(np.uint8).reshape(HEIGHT, WIDTH, 3)
        np.testing.assert_array_equal(decoded, expected)

    def test_rejects_empty_garbage_and_unsupported_formats(self):
        codec = OpenCvCodec()
        for data in (b"", b"isto nao e uma imagem", encode(".bmp")):
            with self.subTest(size=len(data)):
                self.assertIsNone(codec.decode(data))

    def test_declared_resolution_above_the_limit_is_rejected_without_decoding(self):
        codec = OpenCvCodec()
        for bomb in (png_header(100_000, 100_000), jpeg_header(65_535, 65_535)):
            with self.subTest(size=len(bomb)), mock.patch("app.infrastructure.opencv_codec.cv2.imdecode") as imdecode:
                self.assertIsNone(codec.decode(bomb))
                imdecode.assert_not_called()

    def test_limit_is_inclusive_and_configurable(self):
        data = encode(".png")
        self.assertIsNotNone(OpenCvCodec(max_pixels=WIDTH * HEIGHT).decode(data))
        self.assertIsNone(OpenCvCodec(max_pixels=WIDTH * HEIGHT - 1).decode(data))

    def test_default_limit_is_far_above_the_camera_resolution(self):
        self.assertGreater(MAX_PIXELS, 1600 * 1200 * 10)  # UXGA, a maior resolução da OV2640


if __name__ == "__main__":
    unittest.main()
