"""Baixa os pesos pré-treinados yolo11n.pt (COCO) para models/, usando a API oficial do Ultralytics.

Requer acesso à internet na máquina onde for executado. Uso: python scripts/download_weights.py
"""
from __future__ import annotations

import shutil
import sys
from pathlib import Path

MODELS_DIR = Path(__file__).resolve().parent.parent / "models"
WEIGHTS_NAME = "yolo11n.pt"


def main() -> None:
    target = MODELS_DIR / WEIGHTS_NAME
    if target.is_file():
        print(f"{target} já existe.")
        return
    from ultralytics import YOLO
    from ultralytics.utils import SETTINGS

    YOLO(WEIGHTS_NAME)  # dispara o download automático
    in_working_dir, in_cache = Path.cwd() / WEIGHTS_NAME, Path(SETTINGS["weights_dir"]) / WEIGHTS_NAME
    downloaded = next((p for p in (in_working_dir, in_cache) if p.is_file()), None)
    if downloaded is None:
        sys.exit(f"Download concluído, mas {WEIGHTS_NAME} não foi localizado em: {[str(in_working_dir), str(in_cache)]}")
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    # O arquivo baixado na pasta de execução é um resíduo do download: move para não deixar uma cópia solta.
    # O do cache do Ultralytics é reaproveitado por outros projetos, então é copiado.
    (shutil.move if downloaded == in_working_dir else shutil.copy2)(downloaded, target)
    print(f"Pesos disponíveis em {target}")


if __name__ == "__main__":
    main()
