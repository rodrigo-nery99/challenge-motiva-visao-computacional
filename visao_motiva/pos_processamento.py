"""Etapa 4 — pós-processamento: evento candidato (JSON), anonimização (LGPD) e imagem de evidência anotada.

A deduplicação fica no repositório (precisa consultar eventos abertos); ver `Repositorio.buscar_duplicado`.
"""
from __future__ import annotations

import logging
import urllib.request
import uuid
from datetime import datetime
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .config import Config
from .dominio import Decisao, Deteccao, Frame

log = logging.getLogger("visao.anonimizacao")
URL_HAAR = "https://raw.githubusercontent.com/opencv/opencv/4.x/data/haarcascades/{}"
HAAR_ROSTO = "haarcascade_frontalface_default.xml"
HAAR_PLACA = "haarcascade_russian_plate_number.xml"
VEICULOS = {"car", "truck", "bus", "motorcycle", "crashed car", "overturned vehicle", "damaged truck",
            "ambulance", "fire truck", "police car", "tow truck"}

COR_SEVERIDADE = {"CRITICA": (200, 30, 30), "ALTA": (220, 90, 20), "MEDIA": (200, 150, 0), "BAIXA": (40, 110, 200),
                  "NENHUMA": (40, 140, 70)}  # RGB


def novo_event_id(frame: Frame) -> str:
    try:
        ts = datetime.fromisoformat(frame.timestamp.replace("Z", "+00:00")).strftime("%Y%m%dT%H%M%SZ")
    except ValueError:
        ts = "sem-data"
    return f"evt_{ts}_{frame.camera_id}_{uuid.uuid4().hex[:6]}"


def montar_evento(event_id: str, frame: Frame, decisao: Decisao, deteccoes: list[Deteccao], cena: dict | None,
                  qualidade: dict, cfg: Config, modelos: dict, latencia_ms: dict) -> dict:
    """Contrato de dados definido na Sprint 1 (02_Arquitetura), com os campos novos da Sprint 2."""
    tcfg = cfg.tipos.get(decisao.tipo_sugerido, {})
    return {
        "event_id": event_id,
        "status": "PENDENTE_VALIDACAO",
        "notificar_operador": decisao.notificar_operador,
        "tipo_sugerido": decisao.tipo_sugerido,
        "tipos_secundarios": decisao.tipos_secundarios,
        "severidade": decisao.severidade,
        "prioridade": decisao.prioridade,
        "confianca": decisao.confianca,
        "score_ocorrencia": decisao.score_ocorrencia,
        "descricao_tipo": tcfg.get("descricao"),
        "recursos_sugeridos": tcfg.get("recursos_sugeridos", []),
        "motivos": decisao.motivos,
        "origem": frame.metadados(),
        "timestamp": frame.timestamp,
        "deteccoes": [d.dict() for d in deteccoes if d.usada_em or d.classe in VEICULOS | {"person"}],
        "cena": cena,
        "qualidade_imagem": qualidade,
        "evidencias": {"imagem_anotada": f"/v1/eventos/{event_id}/evidencia"},
        "modelo": {**modelos, "versao_regras": cfg.ocorrencias.get("versao"), "versao_sistema": cfg.geral.get("versao_sistema")},
        "latencia_ms": latencia_ms,
        "agrupamento": {"deteccoes_agrupadas": 1, "ultima_deteccao": frame.timestamp},
        "validacao": {"operador_id": None, "decisao": None, "corrigido_para": None, "observacao": None, "timestamp": None},
    }


# ---------------------------------------------------------------------------------------------------------
class Anonimizador:
    """Borra rostos (Haar), placas (Haar, só dentro de veículos) e a cabeça de cada pessoa detectada.

    A cabeça é borrada pela caixa do YOLO porque o Haar falha em rostos pequenos/de perfil, comuns no CFTV.
    """

    def __init__(self, pasta_pesos: Path):
        self.rosto = self._carregar(pasta_pesos / "haar", HAAR_ROSTO)
        self.placa = self._carregar(pasta_pesos / "haar", HAAR_PLACA)

    @staticmethod
    def _carregar(pasta: Path, nome: str):
        arq = pasta / nome
        pasta.mkdir(parents=True, exist_ok=True)
        for tentativa in range(3):
            if arq.exists() and arq.stat().st_size > 1000:
                break
            try:
                tmp = arq.with_suffix(".parcial")
                urllib.request.urlretrieve(URL_HAAR.format(nome), tmp)
                tmp.replace(arq)
            except Exception as e:
                log.warning("download de %s falhou (tentativa %d): %s", nome, tentativa + 1, e)
        c = cv2.CascadeClassifier(str(arq)) if arq.exists() else None
        if c is None or c.empty():
            log.warning("anonimização SEM %s: a imagem de evidência terá só as cabeças borradas (LGPD: verificar)", nome)
            return None
        return c

    @staticmethod
    def _borrar(img, x1, y1, x2, y2):
        h, w = img.shape[:2]
        x1, y1, x2, y2 = max(int(x1), 0), max(int(y1), 0), min(int(x2), w), min(int(y2), h)
        if x2 - x1 < 3 or y2 - y1 < 3:
            return 0
        roi = img[y1:y2, x1:x2]
        k = max(7, (max(x2 - x1, y2 - y1) // 3) | 1)
        img[y1:y2, x1:x2] = cv2.GaussianBlur(roi, (k, k), 0)
        return 1

    def aplicar(self, img: np.ndarray, dets: list[Deteccao]) -> tuple[np.ndarray, dict]:
        out = img.copy()
        n = {"rostos": 0, "cabecas": 0, "placas": 0}
        cinza = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        if self.rosto is not None:
            f = min(1.0, 640 / max(cinza.shape))                  # Haar numa versão reduzida: ~10x mais rápido
            pequena = cv2.resize(cinza, None, fx=f, fy=f, interpolation=cv2.INTER_AREA) if f < 1 else cinza
            for (x, y, w, h) in self.rosto.detectMultiScale(pequena, 1.15, 5, minSize=(16, 16)):
                n["rostos"] += self._borrar(out, x / f, y / f, (x + w) / f, (y + h) / f)
        for d in dets:
            x1, y1, x2, y2 = d.bbox_xyxy
            if d.classe == "person" and (y2 - y1) >= 30:
                cx, meia = (x1 + x2) / 2, 0.35 * (x2 - x1)       # cabeça ≈ faixa central superior da caixa
                n["cabecas"] += self._borrar(out, cx - meia, y1, cx + meia, y1 + 0.22 * (y2 - y1))
            elif d.classe in VEICULOS and self.placa is not None and (x2 - x1) >= 60:
                xi, yi = int(max(x1, 0)), int(max(y1, 0))
                recorte = cinza[yi:int(y2), xi:int(x2)]
                if recorte.size:
                    for (x, y, w, h) in self.placa.detectMultiScale(recorte, 1.1, 4, minSize=(20, 8)):
                        n["placas"] += self._borrar(out, xi + x, yi + y, xi + x + w, yi + y + h)
        return out, n


# ---------------------------------------------------------------------------------------------------------
@lru_cache(maxsize=16)
def _fonte(tamanho: int):
    try:
        from matplotlib import font_manager
        return ImageFont.truetype(font_manager.findfont("DejaVu Sans"), tamanho)
    except Exception:
        return ImageFont.load_default()


def desenhar_evidencia(img: np.ndarray, dets: list[Deteccao], decisao: Decisao, frame: Frame, roi: np.ndarray | None) -> np.ndarray:
    """Imagem que o operador vê no Front-End: caixas, ROI e faixa com a decisão."""
    out = img.copy()
    esp = max(2, out.shape[1] // 500)
    if roi is not None:
        cv2.polylines(out, [roi.astype(np.int32).reshape(-1, 1, 2)], True, (80, 200, 80), esp)
    for d in dets:
        if d.ignorada and d.classe not in VEICULOS | {"person"}:
            continue
        cor = (40, 40, 220) if d.usada_em else (200, 120, 30)       # BGR: vermelho = sustentou a ocorrência
        x1, y1, x2, y2 = map(int, d.bbox_xyxy)
        cv2.rectangle(out, (x1, y1), (x2, y2), cor, esp)
        txt = f"{d.classe} {d.confianca:.2f}"
        (tw, th), _ = cv2.getTextSize(txt, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        cv2.rectangle(out, (x1, max(y1 - th - 6, 0)), (x1 + tw + 4, max(y1, th + 6)), cor, -1)
        cv2.putText(out, txt, (x1 + 2, max(y1 - 4, th + 2)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)

    # faixa superior com acentuação (PIL)
    pil = Image.fromarray(cv2.cvtColor(out, cv2.COLOR_BGR2RGB))
    w = pil.width
    tam = max(14, w // 60)
    alt = int(tam * 2.9)
    faixa = Image.new("RGB", (w, alt), COR_SEVERIDADE.get(decisao.severidade, (60, 60, 60)))
    dr = ImageDraw.Draw(faixa)
    if decisao.notificar_operador:
        l1 = f"NOTIFICAR · {decisao.tipo_sugerido.replace('_', ' ')} · {decisao.severidade} · score {decisao.score_ocorrencia:.2f}"
    else:
        l1 = f"SEM OCORRÊNCIA · score {decisao.score_ocorrencia:.2f} < {decisao.limiar_aplicado:.2f}"
    local = f"km {frame.km}" if frame.km is not None else ""
    l2 = " · ".join(x for x in [frame.camera_id, frame.rodovia or "", local, frame.sentido or "", frame.timestamp,
                                "aguardando validação do operador" if decisao.notificar_operador else ""] if x)
    dr.text((10, 4), l1, fill=(255, 255, 255), font=_fonte(tam))
    dr.text((10, 6 + int(tam * 1.35)), l2, fill=(255, 255, 255), font=_fonte(int(tam * 0.8)))
    final = Image.new("RGB", (w, pil.height + alt))
    final.paste(faixa, (0, 0))
    final.paste(pil, (0, alt))
    return cv2.cvtColor(np.array(final), cv2.COLOR_RGB2BGR)
