"""Versão 1 do agrupamento (histograma HSV), mantida como ponto de entrada compatível.

O conteúdo era idêntico ao de generate.py; a implementação única vive lá para evitar duplicação.
Se generate.py evoluir e você precisar da v1 original, recupere-a do histórico do git (commit 23e7678).
Uso: python pattern_masks/generate_v1_hsv.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from generate import main  # noqa: E402

if __name__ == "__main__":
    main()
