"""Etapa 3.1 — pré-processamento: mede a qualidade da imagem e aplica realce quando ela está escura ou sem contraste.

Na operação, imagem ruim (noite, neblina, lente suja) é a principal causa de erro do modelo. O protótipo:
- reduz imagens muito grandes (`max_lado`);
- mede brilho, contraste e nitidez;
- aplica CLAHE (equalização adaptativa) na luminância quando a cena está escura ou "lavada";
- devolve as métricas para o operador saber que a imagem estava degradada.
"""
from __future__ import annotations

import cv2
import numpy as np


def medir_qualidade(img: np.ndarray, cfg: dict) -> dict:
    cinza = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    brilho = float(cinza.mean())
    contraste = float(cinza.std())
    nitidez = float(cv2.Laplacian(cinza, cv2.CV_64F).var())
    alertas = []
    if brilho < cfg.get("brilho_min", 70):
        alertas.append("ESCURA")
    if contraste < cfg.get("contraste_min", 30):
        alertas.append("BAIXO_CONTRASTE")
    if nitidez < cfg.get("nitidez_min", 40):
        alertas.append("BORRADA")
    return {"brilho": round(brilho, 1), "contraste": round(contraste, 1), "nitidez": round(nitidez, 1),
            "alertas": alertas, "largura": int(img.shape[1]), "altura": int(img.shape[0])}


def aplicar_clahe(img: np.ndarray) -> np.ndarray:
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    l = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8, 8)).apply(l)
    return cv2.cvtColor(cv2.merge((l, a, b)), cv2.COLOR_LAB2BGR)


def pre_processar(img: np.ndarray, cfg: dict) -> tuple[np.ndarray, dict]:
    """Devolve (imagem para inferência, relatório de qualidade)."""
    max_lado = int(cfg.get("max_lado", 1280))
    h, w = img.shape[:2]
    if max(h, w) > max_lado:
        f = max_lado / max(h, w)
        img = cv2.resize(img, (round(w * f), round(h * f)), interpolation=cv2.INTER_AREA)
    q = medir_qualidade(img, cfg)
    q["realce_aplicado"] = False
    if "ESCURA" in q["alertas"] or "BAIXO_CONTRASTE" in q["alertas"]:
        img = aplicar_clahe(img)
        q["realce_aplicado"] = True
    return img, q
