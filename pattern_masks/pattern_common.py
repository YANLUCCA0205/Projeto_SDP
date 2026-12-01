"""Utilidades compartilhadas pelos scripts experimentais de pattern_masks.

Caixas são listas [x1, y1, x2, y2] em pixels, com (x1, y1) no canto superior esquerdo.
"""
from __future__ import annotations

import json
import os
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
# GPU 0 por padrão (comportamento original dos experimentos); SDP_DEVICE=cpu permite rodar sem GPU.
DEVICE: int | str = os.environ.get("SDP_DEVICE") or 0
NMS_IOU = 0.5

Box = Sequence[float]


def box_area(box: Box) -> float:
    return max(0, box[2] - box[0]) * max(0, box[3] - box[1])


def intersection_area(a: Box, b: Box) -> float:
    width = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    height = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    return width * height


def coverage(region: Box, other: Box) -> float:
    """Fração da área de `region` ocupada por `other`."""
    return intersection_area(region, other) / max(box_area(region), 1)


def iou(a: Box, b: Box) -> float:
    intersection = intersection_area(a, b)
    return intersection / max(box_area(a) + box_area(b) - intersection, 1)


def vertical_overlap(a: Box, b: Box) -> float:
    """Sobreposição vertical relativa à menor das duas alturas (1.0 = mesma faixa)."""
    overlap = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    return overlap / max(min(a[3] - a[1], b[3] - b[1]), 1)


def read_image(path: Path) -> np.ndarray:
    image = cv2.imread(str(path))
    if image is None:
        raise FileNotFoundError(f"Imagem nao encontrada: {path}")
    return image


def predict_boxes(model_path: Path, source: Path, *, conf: float, imgsz: int) -> list[tuple[list[float], float]]:
    """Executa o YOLO e devolve (xyxy, confiança) de cada detecção."""
    if not Path(model_path).is_file():
        raise FileNotFoundError(f"Modelo ausente: {model_path}")
    from ultralytics import YOLO  # import tardio: as funções puras deste pacote não dependem do ultralytics

    result = YOLO(str(model_path)).predict(
        source=str(source), imgsz=imgsz, conf=conf, iou=NMS_IOU, device=DEVICE, verbose=False
    )[0]
    return [(box.xyxy[0].cpu().tolist(), float(box.conf.item())) for box in result.boxes]


def read_json(path: Path) -> Any:
    with open(path, encoding="utf-8") as file:
        return json.load(file)


def write_json(path: Path, data: Any) -> None:
    with open(path, "w", encoding="utf-8") as file:
        json.dump(data, file, indent=2, ensure_ascii=False)
