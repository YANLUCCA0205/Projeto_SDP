"""Agrupa as embalagens detectadas por semelhança de cor (histograma HSV) e gera máscaras por grupo.

Agrupamento incremental experimental: não representa identificação definitiva de SKUs.
Uso: python pattern_masks/generate.py   (SDP_DEVICE=cpu para rodar sem GPU)
"""
from __future__ import annotations

import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from pattern_common import ROOT, predict_boxes, read_image, write_json  # noqa: E402

MODEL = ROOT / "runs/train/teste_inicial/weights/best.pt"
SOURCE = ROOT / "testes_reais/foto_1.jpg"
OUTPUT = ROOT / "runs/pattern_masks/foto_1"

CONF = 0.35
IMGSZ = 1280
SIMILARITY = 0.90

HIST_BINS = [24, 16]  # matiz (H) x saturação (S)
HIST_RANGES = [0, 180, 0, 256]
COLOR_SEED = 42
OVERLAY_ALPHA = 0.25


def describe(crop):
    """Extrai um histograma de cores HSV normalizado."""
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    hist = cv2.calcHist([hsv], [0, 1], None, HIST_BINS, HIST_RANGES)
    cv2.normalize(hist, hist)
    return hist.astype(np.float32)


def similarity(a, b):
    return float(cv2.compareHist(a, b, cv2.HISTCMP_CORREL))


def clamp_box(coords, width: int, height: int) -> list[int]:
    x1, y1, x2, y2 = (int(c) for c in coords)
    return [max(0, x1), max(0, y1), min(width, x2), min(height, y2)]


def closest_group(descriptor, descriptors) -> tuple[int | None, float]:
    best_group, best_score = None, -2.0
    for group_id, reference in enumerate(descriptors):
        score = similarity(descriptor, reference)
        if score > best_score:
            best_group, best_score = group_id, score
    return best_group, best_score


def group_detections(image: np.ndarray, boxes) -> tuple[list[list[list[int]]], list[dict]]:
    """Atribui cada caixa ao grupo de cor mais parecido, criando um novo abaixo de SIMILARITY."""
    height, width = image.shape[:2]
    descriptors, groups, detections = [], [], []
    for coords, confidence in boxes:
        box = clamp_box(coords, width, height)
        x1, y1, x2, y2 = box
        crop = image[y1:y2, x1:x2]
        if crop.size == 0:
            continue
        descriptor = describe(crop)
        group_id, score = closest_group(descriptor, descriptors)
        if group_id is None or score < SIMILARITY:
            group_id = len(descriptors)
            descriptors.append(descriptor)
            groups.append([])
        groups[group_id].append(box)
        detections.append({"group_id": group_id, "bbox": box, "confidence": round(confidence, 4)})
    return groups, detections


def render(image: np.ndarray, groups) -> np.ndarray:
    """Desenha os grupos e grava uma máscara binária por grupo em OUTPUT."""
    height, width = image.shape[:2]
    overlay = image.copy()
    output_image = image.copy()
    colors = np.random.default_rng(COLOR_SEED).integers(40, 255, size=(max(len(groups), 1), 3))
    for group_id, boxes in enumerate(groups):
        color = tuple(int(v) for v in colors[group_id])
        mask = np.zeros((height, width), dtype=np.uint8)
        for x1, y1, x2, y2 in boxes:
            cv2.rectangle(mask, (x1, y1), (x2, y2), 255, -1)
            cv2.rectangle(overlay, (x1, y1), (x2, y2), color, -1)
            cv2.rectangle(output_image, (x1, y1), (x2, y2), color, 2)
            cv2.putText(output_image, f"P{group_id + 1}", (x1, max(y1 - 6, 15)), cv2.FONT_HERSHEY_SIMPLEX,
                        0.55, color, 2)
        cv2.imwrite(str(OUTPUT / f"mask_P{group_id + 1}.png"), mask)
    return cv2.addWeighted(overlay, OVERLAY_ALPHA, output_image, 1 - OVERLAY_ALPHA, 0)


def main():
    image = read_image(SOURCE)
    OUTPUT.mkdir(parents=True, exist_ok=True)
    groups, detections = group_detections(image, predict_boxes(MODEL, SOURCE, conf=CONF, imgsz=IMGSZ))

    cv2.imwrite(str(OUTPUT / "patterns_visual.png"), render(image, groups))
    height, width = image.shape[:2]
    write_json(OUTPUT / "patterns.json", {
        "source": str(SOURCE),
        "model": str(MODEL),
        "image_size": [width, height],
        "method": "HSV histogram correlation",
        "similarity_threshold": SIMILARITY,
        "groups": len(groups),
        "detections": detections,
    })

    print(f"Deteccoes: {len(detections)}")
    print(f"Grupos visuais: {len(groups)}")
    print(f"Resultados: {OUTPUT}")


if __name__ == "__main__":
    main()
