"""Procura vãos suspeitos entre embalagens do mesmo grupo visual (saída de generate.py).

Os candidatos são apenas indícios espaciais: não comprovam ruptura de estoque.
Uso: python pattern_masks/detect_gaps.py (depois de generate.py)
"""
from __future__ import annotations

import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from pattern_common import ROOT, coverage, iou, read_image, read_json, vertical_overlap, write_json  # noqa: E402

INPUT = ROOT / "runs/pattern_masks/foto_1/patterns.json"
OUTPUT = ROOT / "runs/ruptures/foto_1"

# Parâmetros iniciais, sujeitos a calibração
MIN_GAP_RATIO = 0.55
MAX_GAP_RATIO = 2.5
MIN_VERTICAL_OVERLAP = 0.60
MIN_CONFIDENCE = 0.35
MAX_OCCUPIED_RATIO = 0.30  # acima disso, o vão está ocupado por outro objeto
MAX_DUPLICATE_IOU = 0.50

FILL_COLOR = (0, 200, 255)
BORDER_COLOR = (0, 170, 255)
TEXT_COLOR = (0, 120, 255)
FILL_ALPHA = 0.30


def occupied_by_other(gap, detections, exclude):
    """Verifica se outro objeto ocupa a região suspeita."""
    return any(
        coverage(gap, item["bbox"]) > MAX_OCCUPIED_RATIO
        for index, item in enumerate(detections)
        if index not in exclude
    )


def group_by_pattern(detections: list[dict]) -> dict[int, list[tuple[int, dict]]]:
    groups: dict[int, list[tuple[int, dict]]] = {}
    for index, item in enumerate(detections):
        groups.setdefault(item["group_id"], []).append((index, item))
    return groups


def gap_between(a, b, detections, exclude) -> tuple[list[int], float] | None:
    """Vão entre duas embalagens alinhadas (a à esquerda de b), ou None se não for suspeito."""
    if vertical_overlap(a, b) < MIN_VERTICAL_OVERLAP:
        return None
    typical_width = ((a[2] - a[0]) + (b[2] - b[0])) / 2
    gap_width = b[0] - a[2]
    if typical_width <= 0 or gap_width <= 0:
        return None
    ratio = gap_width / typical_width
    if not MIN_GAP_RATIO <= ratio <= MAX_GAP_RATIO:
        return None
    # Usa a faixa vertical comum às embalagens
    gap = [int(a[2]), int(max(a[1], b[1])), int(b[0]), int(min(a[3], b[3]))]
    if occupied_by_other(gap, detections, exclude):
        return None
    return gap, ratio


def find_candidates(detections: list[dict]) -> list[dict]:
    candidates = []
    for group_id, objects in group_by_pattern(detections).items():
        objects.sort(key=lambda entry: entry[1]["bbox"][0])
        for i, (index_a, item_a) in enumerate(objects):
            for index_b, item_b in objects[i + 1:]:
                found = gap_between(item_a["bbox"], item_b["bbox"], detections, {index_a, index_b})
                if found is None:
                    continue
                gap, ratio = found
                candidates.append({
                    "group_id": int(group_id),
                    "bbox": gap,
                    "relative_gap": round(float(ratio), 3),
                    "status": "possivel_falta",
                    "method": "spatial_gap",
                })
    return candidates


def deduplicate(candidates: list[dict]) -> list[dict]:
    """Mantém os maiores vãos e descarta os muito sobrepostos a um já selecionado."""
    selected: list[dict] = []
    for candidate in sorted(candidates, key=lambda c: c["relative_gap"], reverse=True):
        if all(iou(candidate["bbox"], existing["bbox"]) <= MAX_DUPLICATE_IOU for existing in selected):
            selected.append(candidate)
    return selected


def render(image: np.ndarray, selected: list[dict]) -> np.ndarray:
    overlay = image.copy()
    for candidate in selected:
        x1, y1, x2, y2 = candidate["bbox"]
        cv2.rectangle(overlay, (x1, y1), (x2, y2), FILL_COLOR, -1)
    visual = cv2.addWeighted(overlay, FILL_ALPHA, image, 1 - FILL_ALPHA, 0)
    for candidate in selected:
        x1, y1, x2, y2 = candidate["bbox"]
        cv2.rectangle(visual, (x1, y1), (x2, y2), BORDER_COLOR, 2)
        cv2.putText(visual, "POSSIVEL FALTA", (x1, max(15, y1 - 5)), cv2.FONT_HERSHEY_SIMPLEX, 0.40, TEXT_COLOR, 1)
    return visual


def main():
    data = read_json(INPUT)
    source = Path(data["source"])
    image = read_image(source)
    OUTPUT.mkdir(parents=True, exist_ok=True)

    detections = [d for d in data["detections"] if d["confidence"] >= MIN_CONFIDENCE]
    selected = deduplicate(find_candidates(detections))

    cv2.imwrite(str(OUTPUT / "gaps_visual.png"), render(image, selected))
    write_json(OUTPUT / "gaps.json", {
        "source": str(source),
        "method": "spatial_gap_v1",
        "candidate_count": len(selected),
        "candidates": selected,
        "warning": "Candidatos espaciais nao comprovam ruptura de estoque.",
    })

    print(f"Objetos analisados: {len(detections)}")
    print(f"Grupos analisados: {len({d['group_id'] for d in detections})}")
    print(f"Vaos suspeitos: {len(selected)}")
    print(f"Resultados: {OUTPUT}")


if __name__ == "__main__":
    main()
