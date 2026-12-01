"""Exportação dos eventos para CSV com Pandas (TCC, seção 3.6), usando os nomes de coluna da seção 2.5-b."""
from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import pandas as pd

COLUMNS = {
    "id_ruptura": "ID_Ruptura",
    "camera_id": "Camera",
    "data": "Data",
    "h_inicio": "H_Inicio",
    "h_fim": "H_Fim",
    "tempo_ruptura_min": "Tempo_Ruptura_Min",
    "produto": "Produto",
    "categoria": "Categoria",
    "corredor": "Corredor",
    "funcionario": "Funcionario",
    "fluxo_de_cliente": "Fluxo_de_Cliente",
    "status": "Status",
}


# Planilhas interpretam células iniciadas por estes caracteres como fórmulas. Nomes de funcionário chegam por
# POST /shifts e os de produto por arquivo de configuração, então precisam ser neutralizados na exportação.
FORMULA_PREFIXES = ("=", "+", "-", "@", "\t", "\r")
FORMULA_ESCAPE = "'"


def _neutralize_formula(value: Any) -> Any:
    if isinstance(value, str) and value.startswith(FORMULA_PREFIXES):
        return FORMULA_ESCAPE + value
    return value


def records_to_csv(records: Sequence[dict[str, Any]]) -> str:
    frame = pd.DataFrame(list(records), columns=list(COLUMNS)).rename(columns=COLUMNS)
    return frame.map(_neutralize_formula).to_csv(index=False)
