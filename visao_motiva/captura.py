"""Etapas 1 e 2 — captura e ingestão: transforma bytes, arquivos ou vídeo em `Frame` com metadados."""
from __future__ import annotations

from pathlib import Path
from typing import Iterator

import cv2
import numpy as np

from .config import Camera
from .dominio import Frame, agora_iso


class ImagemInvalida(ValueError):
    """Arquivo enviado não é uma imagem que o OpenCV consiga decodificar."""


def decodificar_imagem(dados: bytes) -> np.ndarray:
    img = cv2.imdecode(np.frombuffer(dados, np.uint8), cv2.IMREAD_COLOR)
    if img is None or img.size == 0:
        raise ImagemInvalida("não foi possível decodificar a imagem (formatos aceitos: JPG, PNG, BMP, WEBP)")
    return img


def ler_imagem(caminho: str | Path) -> np.ndarray:
    return decodificar_imagem(Path(caminho).read_bytes())


def montar_frame(imagem: np.ndarray, camera: Camera, *, origem: str = "", timestamp: str | None = None,
                 fonte: str | None = None, km: float | None = None, sentido: str | None = None,
                 rodovia: str | None = None) -> Frame:
    """Anexa os metadados. Câmera cadastrada → dados do cadastro; upload avulso → o que veio na requisição."""
    return Frame(
        imagem=imagem,
        camera_id=camera.camera_id,
        km=camera.km if camera.cadastrada and camera.km is not None else km,
        sentido=camera.sentido if camera.cadastrada and camera.sentido else sentido,
        rodovia=camera.rodovia if camera.cadastrada and camera.rodovia else rodovia,
        fonte=fonte or ("CFTV" if camera.cadastrada else "UPLOAD"),
        timestamp=timestamp or agora_iso(),
        origem=origem,
    )


def capturar_frames_video(fonte: str, fps_amostragem: float = 2, max_frames: int | None = None) -> Iterator[tuple[int, float, np.ndarray]]:
    """Lê vídeo ou stream RTSP e devolve (índice, segundo, imagem) a `fps_amostragem` (código da PoC, Sprint 1)."""
    cap = cv2.VideoCapture(fonte)
    fps_origem = cap.get(cv2.CAP_PROP_FPS) or 30
    passo = max(int(round(fps_origem / fps_amostragem)), 1)
    i = n = 0
    while cap.isOpened():
        ok, img = cap.read()
        if not ok or (max_frames and n >= max_frames):
            break
        if i % passo == 0:
            n += 1
            yield i, i / fps_origem, img
        i += 1
    cap.release()
