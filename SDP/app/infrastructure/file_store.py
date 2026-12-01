"""Armazenamento de imagens em disco (TCC, seções 4.4 e 6.3).

Diferente da versão do TCC (nome fixo, sobrescrito a cada requisição), cada captura recebe nome único com
timestamp, o que mantém histórico e elimina a condição de corrida (limitação 8-c). A "última imagem" continua
disponível por câmera, gravada de forma atômica.
"""
from __future__ import annotations

import os
import uuid
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

TIMESTAMP_FORMAT = "%Y%m%d_%H%M%S_%f"
LATEST_RECEIVED_STEM = "ultima_imagem"
LATEST_ANNOTATED_NAME = "ultima_deteccao.jpg"
ANNOTATED_EXTENSION = ".jpg"


class FileImageStore:
    def __init__(self, received_dir: Path, results_dir: Path) -> None:
        self._received_dir = received_dir
        self._results_dir = results_dir

    def save_received(self, data: bytes, camera_id: str, extension: str, at: datetime) -> Path:
        directory = self._camera_dir(self._received_dir, camera_id)
        name = f"{at.strftime(TIMESTAMP_FORMAT)}{extension}"
        return self._save(directory, name, f"{LATEST_RECEIVED_STEM}{extension}", data)

    def save_annotated(self, image: np.ndarray, camera_id: str, at: datetime) -> Path:
        directory = self._camera_dir(self._results_dir, camera_id)
        name = f"{at.strftime(TIMESTAMP_FORMAT)}{ANNOTATED_EXTENSION}"
        # Codifica uma única vez; os mesmos bytes vão para o histórico e para a "última detecção".
        return self._save(directory, name, LATEST_ANNOTATED_NAME, self._encode(image, directory))

    @staticmethod
    def _camera_dir(root: Path, camera_id: str) -> Path:
        directory = root / camera_id
        directory.mkdir(parents=True, exist_ok=True)
        return directory

    @staticmethod
    def _encode(image: np.ndarray, directory: Path) -> bytes:
        ok, buffer = cv2.imencode(ANNOTATED_EXTENSION, image)
        if not ok:
            raise OSError(f"Não foi possível codificar a imagem anotada para {directory}")
        return buffer.tobytes()

    def _save(self, directory: Path, name: str, latest_name: str, data: bytes) -> Path:
        path = directory / name
        path.write_bytes(data)
        self._replace_atomically(directory / latest_name, data)
        return path

    @staticmethod
    def _replace_atomically(target: Path, data: bytes) -> None:
        # Nome temporário único por gravação: requisições simultâneas da mesma câmera (threads do mesmo
        # processo) não podem compartilhar o arquivo temporário.
        temporary = target.with_name(f"{target.stem}.{os.getpid()}.{uuid.uuid4().hex}.tmp{target.suffix}")
        try:
            temporary.write_bytes(data)
            os.replace(temporary, target)
        except BaseException:
            temporary.unlink(missing_ok=True)
            raise
