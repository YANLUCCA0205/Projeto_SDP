"""Cobertura visual por prateleira e vãos candidatos, a partir das faixas de shelf_analysis.py.

Cobertura visual e lacunas não comprovam ruptura de estoque.
Uso: python pattern_masks/occupancy_analysis.py (depois de shelf_analysis.py; SDP_DEVICE=cpu sem GPU)
"""
from __future__ import annotations

import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from pattern_common import (  # noqa: E402
    ROOT,
    coverage,
    intersection_area,
    predict_boxes,
    read_image,
    read_json,
    vertical_overlap,
    write_json,
)

IMAGE = ROOT / "testes_reais/gondola_petyan.jpg"
MODEL = ROOT / "runs/train/teste_inicial/weights/best.pt"
SHELVES_JSON = ROOT / "runs/shelf_analysis/petyan/shelves.json"
OUTPUT = ROOT / "runs/occupancy/petyan"

CONF = 0.25
IMGSZ = 1280
MIN_GAP_WIDTH = 35
MIN_OVERLAP = 0.50
MAX_OCCUPIED_RATIO = 0.20  # acima disso, o vão está ocupado por outra caixa
MAX_DUPLICATE_RATIO = 0.5

DETECTION_COLOR = (0, 220, 0)
GAP_COLOR = (0, 165, 255)
SHELF_COLOR = (255, 255, 0)
TEXT_COLOR = (0, 0, 255)


def to_detections(boxes) -> list[dict]:
    detections = []
    for coords, confidence in boxes:
        x1, y1, x2, y2 = map(int, coords)
        if x2 > x1 and y2 > y1:
            detections.append({"bbox": [x1, y1, x2, y2], "confidence": confidence})
    return detections


def assign_to_shelves(detections: list[dict], shelves: list[dict], width: int) -> list[list[dict]]:
    """Aloca cada detecção na prateleira com maior interseção (a primeira, em empate).

    O resultado segue a ordem de `shelves`; detecções que não tocam nenhuma prateleira ficam de fora.
    """
    regions = [[0, shelf["y1"], width, shelf["y2"]] for shelf in shelves]
    assigned: list[list[dict]] = [[] for _ in shelves]
    if not regions:
        return assigned
    for detection in detections:
        areas = [intersection_area(detection["bbox"], region) for region in regions]
        best = max(range(len(areas)), key=areas.__getitem__)
        if areas[best] > 0:
            assigned[best].append(detection)
    return assigned


def find_gaps(assigned: list[dict], top: int, bottom: int) -> list[list[int]]:
    """Para cada caixa, o primeiro vão livre à direita com largura mínima, sem duplicatas."""
    gaps = []
    ordered = sorted(assigned, key=lambda d: d["bbox"][0])
    for i, a in enumerate(ordered):
        a_box = a["bbox"]
        for b in ordered[i + 1:]:
            b_box = b["bbox"]
            if vertical_overlap(a_box, b_box) < MIN_OVERLAP or b_box[0] - a_box[2] < MIN_GAP_WIDTH:
                continue
            gy1 = max(a_box[1], b_box[1], top)
            gy2 = min(a_box[3], b_box[3], bottom)
            if gy2 <= gy1:
                continue
            gap_box = [a_box[2], gy1, b_box[0], gy2]
            # Evita sinalizar regiões ocupadas por outras caixas detectadas.
            if any(coverage(gap_box, d["bbox"]) > MAX_OCCUPIED_RATIO for d in assigned):
                continue
            gaps.append(gap_box)
            break
    return deduplicate(gaps)


def deduplicate(gaps: list[list[int]]) -> list[list[int]]:
    unique: list[list[int]] = []
    for gap in gaps:
        if not any(coverage(gap, old) > MAX_DUPLICATE_RATIO for old in unique):
            unique.append(gap)
    return unique


def shelf_mask(assigned: list[dict], top: int, bottom: int, width: int) -> np.ndarray:
    """Máscara binária da prateleira: união das caixas detectadas, em coordenadas locais."""
    region_height = bottom - top
    mask = np.zeros((region_height, width), dtype=np.uint8)
    for det in assigned:
        x1, y1, x2, y2 = det["bbox"]
        ly1 = max(0, y1 - top)
        ly2 = min(region_height, y2 - top)
        if ly2 > ly1:
            cv2.rectangle(mask, (x1, ly1), (x2, ly2), 255, -1)
    return mask


def measure_shelf(shelf: dict, assigned: list[dict], width: int) -> tuple[np.ndarray, list[list[int]], float]:
    """Máscara, vãos candidatos e razão de cobertura (de 0 a 1) de uma prateleira."""
    top, bottom = shelf["y1"], shelf["y2"]
    mask = shelf_mask(assigned, top, bottom, width)
    ratio = float(np.count_nonzero(mask)) / max(mask.size, 1)
    return mask, find_gaps(assigned, top, bottom), ratio


def draw_shelf(visual: np.ndarray, shelf: dict, assigned: list[dict], gaps: list[list[int]], ratio: float) -> None:
    """Desenha detecções, vãos, faixa e rótulo da prateleira sobre a imagem de saída."""
    height, width = visual.shape[:2]
    for x1, y1, x2, y2 in (det["bbox"] for det in assigned):
        cv2.rectangle(visual, (x1, y1), (x2, y2), DETECTION_COLOR, 2)
    for x1, y1, x2, y2 in gaps:
        cv2.rectangle(visual, (x1, y1), (x2, y2), GAP_COLOR, 3)
    cv2.rectangle(visual, (0, shelf["y1"]), (width - 1, shelf["y2"]), SHELF_COLOR, 3)
    cv2.putText(visual, f"P{shelf['id']} | {len(assigned)} objetos | Cobertura: {ratio:.1%}",
                (20, min(shelf["y1"] + 45, height - 10)), cv2.FONT_HERSHEY_SIMPLEX, 0.8, TEXT_COLOR, 2)


def shelf_report(shelf_id: int, assigned: list[dict], gaps: list[list[int]], ratio: float) -> dict:
    return {
        "shelf_id": shelf_id,
        "detections": len(assigned),
        "coverage_percent": round(ratio * 100, 2),
        "suspected_gaps": gaps,
        "gap_count": len(gaps),
    }


def main():
    image = read_image(IMAGE)
    height, width = image.shape[:2]
    config = read_json(SHELVES_JSON)
    if config["image_size"] != [width, height]:
        raise ValueError("Dimensoes do mapa e da imagem diferentes")

    detections = to_detections(predict_boxes(MODEL, IMAGE, conf=CONF, imgsz=IMGSZ))
    OUTPUT.mkdir(parents=True, exist_ok=True)
    visual = image.copy()
    report = []

    for shelf, assigned in zip(config["shelves"], assign_to_shelves(detections, config["shelves"], width), strict=True):
        mask, gaps, ratio = measure_shelf(shelf, assigned, width)
        draw_shelf(visual, shelf, assigned, gaps, ratio)
        cv2.imwrite(str(OUTPUT / f"mask_shelf_{shelf['id']}.png"), mask)
        report.append(shelf_report(shelf["id"], assigned, gaps, ratio))

    cv2.imwrite(str(OUTPUT / "occupancy_visual.png"), visual)
    write_json(OUTPUT / "occupancy.json", {
        "source": str(IMAGE),
        "method": "bbox_occupancy_v1",
        "warning": "Cobertura visual e lacunas nao comprovam ruptura de estoque.",
        "shelves": report,
    })

    print("\nRESULTADOS DA ANALISE")
    for shelf in report:
        print(
            f"Prateleira {shelf['shelf_id']}: {shelf['detections']} deteccoes | "
            f"{shelf['coverage_percent']}% cobertura | {shelf['gap_count']} vaos candidatos"
        )
    print(f"\nArquivos salvos em: {OUTPUT}")


if __name__ == "__main__":
    main()
