"""Decodificação de bytes e anotação de imagens com OpenCV/NumPy (TCC, seção 3.5)."""
from __future__ import annotations

import struct
from collections.abc import Sequence

import cv2
import numpy as np

from app.domain.detection import Detection

PALETTE_BGR = (
    (86, 180, 233), (0, 158, 115), (240, 228, 66), (213, 94, 0),
    (204, 121, 167), (0, 114, 178), (230, 159, 0), (140, 140, 140),
)
BOX_THICKNESS = 2
FONT = cv2.FONT_HERSHEY_SIMPLEX
FONT_SCALE = 0.5
TEXT_COLOR_BGR = (0, 0, 0)
LABEL_PADDING = 3

# Limite de resolução aceito na decodificação. A ESP32-CAM entrega no máximo UXGA (1600x1200 = 1,9 MP); o limite
# folgado só existe para barrar "imagens bomba": um PNG/JPEG de poucos KB cujo cabeçalho declara dezenas de
# megapixels faria o decodificador alocar gigabytes antes de qualquer outra validação.
MAX_PIXELS = 25_000_000

PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"
PNG_IHDR_END = 24  # assinatura (8) + tamanho do bloco (4) + "IHDR" (4) + largura (4) + altura (4)
JPEG_SIGNATURE = b"\xff\xd8"
# Marcadores SOF (início de quadro) que carregam as dimensões; C4, C8 e CC não são SOF.
JPEG_SOF_MARKERS = frozenset({0xC0, 0xC1, 0xC2, 0xC3, 0xC5, 0xC6, 0xC7, 0xC9, 0xCA, 0xCB, 0xCD, 0xCE, 0xCF})
JPEG_STANDALONE_MARKERS = frozenset({0x01, *range(0xD0, 0xDA)})  # sem campo de tamanho: RSTn, SOI, EOI, TEM
JPEG_SOS_MARKER = 0xDA  # início dos dados comprimidos: os marcadores de dimensão já ficaram para trás


def image_dimensions(data: bytes) -> tuple[int, int] | None:
    """Largura e altura lidas do cabeçalho de um PNG ou JPEG, sem decodificar pixels. None se não for nenhum dos dois."""
    if data.startswith(PNG_SIGNATURE):
        return _png_dimensions(data)
    if data.startswith(JPEG_SIGNATURE):
        return _jpeg_dimensions(data)
    return None


def _png_dimensions(data: bytes) -> tuple[int, int] | None:
    if len(data) < PNG_IHDR_END or data[12:16] != b"IHDR":
        return None
    width, height = struct.unpack(">II", data[16:PNG_IHDR_END])
    return width, height


def _jpeg_dimensions(data: bytes) -> tuple[int, int] | None:
    position, size = len(JPEG_SIGNATURE), len(data)
    while position + 4 <= size:
        if data[position] != 0xFF:
            return None
        marker = data[position + 1]
        if marker == 0xFF:  # byte de preenchimento antes do marcador
            position += 1
            continue
        if marker in JPEG_STANDALONE_MARKERS:
            position += 2
            continue
        if marker == JPEG_SOS_MARKER:
            return None
        (length,) = struct.unpack(">H", data[position + 2 : position + 4])
        if marker in JPEG_SOF_MARKERS:
            return _jpeg_frame_size(data, position)
        position += 2 + length
    return None


def _jpeg_frame_size(data: bytes, marker_position: int) -> tuple[int, int] | None:
    # marcador (2) + tamanho (2) + precisão (1) + altura (2) + largura (2)
    frame = data[marker_position + 5 : marker_position + 9]
    if len(frame) < 4:
        return None
    height, width = struct.unpack(">HH", frame)
    return width, height


class OpenCvCodec:
    def __init__(self, max_pixels: int = MAX_PIXELS) -> None:
        self._max_pixels = max_pixels

    def decode(self, data: bytes) -> np.ndarray | None:
        """Decodifica em modo colorido, garantindo imagem de três canais (TCC 6.1).

        Devolve None para dados vazios, que não sejam PNG/JPEG (únicos tipos aceitos pela API), corrompidos ou
        com resolução declarada acima de `max_pixels`.
        """
        dimensions = image_dimensions(data)
        if dimensions is None or dimensions[0] * dimensions[1] > self._max_pixels:
            return None
        return cv2.imdecode(np.frombuffer(data, dtype=np.uint8), cv2.IMREAD_COLOR)

    def annotate(self, image: np.ndarray, detections: Sequence[Detection]) -> np.ndarray:
        annotated = image.copy()
        for detection in detections:
            self._draw(annotated, detection)
        return annotated

    def _draw(self, image: np.ndarray, detection: Detection) -> None:
        color = PALETTE_BGR[detection.class_id % len(PALETTE_BGR)]
        box = detection.bbox
        top_left = (int(box.x1), int(box.y1))
        cv2.rectangle(image, top_left, (int(box.x2), int(box.y2)), color, BOX_THICKNESS)
        label = f"{detection.class_name} {detection.confidence:.2f}"
        self._draw_label(image, label, top_left, color)

    @staticmethod
    def _draw_label(image: np.ndarray, label: str, origin: tuple[int, int], color) -> None:
        (width, height), baseline = cv2.getTextSize(label, FONT, FONT_SCALE, 1)
        x, y = origin
        top = max(y - height - baseline - LABEL_PADDING, 0)
        cv2.rectangle(image, (x, top), (x + width + LABEL_PADDING, top + height + baseline + LABEL_PADDING), color, -1)
        cv2.putText(image, label, (x + 1, top + height + 1), FONT, FONT_SCALE, TEXT_COLOR_BGR, 1, cv2.LINE_AA)
