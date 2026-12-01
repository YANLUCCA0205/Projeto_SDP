"""Mapeia as faixas verticais (prateleiras) da gôndola de referência e grava shelves.json.

As faixas são aproximadas, medidas numa imagem de referência e escaladas para a altura real da foto.
Uso: python pattern_masks/shelf_analysis.py (antes de occupancy_analysis.py)
"""
from __future__ import annotations

import sys
from pathlib import Path

import cv2

sys.path.insert(0, str(Path(__file__).resolve().parent))
from pattern_common import ROOT, read_image, write_json  # noqa: E402

SOURCE = ROOT / "testes_reais/gondola_petyan.jpg"
OUTPUT = ROOT / "runs/shelf_analysis/petyan"

# Regiões aproximadas (y1, y2) na imagem de referência 928x1648; ajuste após visualizar o resultado.
REFERENCE_HEIGHT = 1648
SHELVES_REFERENCE = [
    (130, 290),
    (320, 510),
    (540, 710),
    (750, 925),
    (970, 1205),
    (1240, 1495),
]


def scale_shelves(height: int) -> list[dict]:
    """Converte as faixas de referência para a altura real, descartando as que ficam vazias.

    Os IDs seguem a ordem de SHELVES_REFERENCE (começando em 1), mesmo quando uma faixa é descartada.
    """
    shelves = []
    for index, (y1, y2) in enumerate(SHELVES_REFERENCE, 1):
        y1 = max(0, min(round(y1 * height / REFERENCE_HEIGHT), height))
        y2 = max(0, min(round(y2 * height / REFERENCE_HEIGHT), height))
        if y2 > y1:
            shelves.append({"id": index, "y1": y1, "y2": y2})
    return shelves


def main():
    image = read_image(SOURCE)
    height, width = image.shape[:2]
    print(f"Dimensoes da imagem: {width} x {height}")
    OUTPUT.mkdir(parents=True, exist_ok=True)

    shelves = scale_shelves(height)
    visual = image.copy()
    for shelf in shelves:
        y1, y2 = shelf["y1"], shelf["y2"]
        cv2.rectangle(visual, (0, y1), (width - 1, y2), (0, 255, 255), 2)
        cv2.putText(visual, f"PRATELEIRA {shelf['id']}", (15, min(y1 + 30, height - 10)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.75, (0, 0, 255), 2)

    cv2.imwrite(str(OUTPUT / "shelves_visual.png"), visual)
    write_json(OUTPUT / "shelves.json", {"source": str(SOURCE), "image_size": [width, height], "shelves": shelves})

    print(f"Prateleiras mapeadas: {len(shelves)}")
    print(f"Resultados: {OUTPUT}")


if __name__ == "__main__":
    main()
