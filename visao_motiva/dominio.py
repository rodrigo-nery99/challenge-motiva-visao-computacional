"""Estruturas de dados que circulam entre as etapas do pipeline."""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone

import numpy as np


def agora_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


@dataclass
class Frame:
    """Imagem + metadados de origem (etapas 1 e 2 da arquitetura: captura e ingestão)."""
    imagem: np.ndarray                     # BGR (padrão OpenCV)
    camera_id: str = "UPLOAD"
    km: float | None = None
    sentido: str | None = None
    rodovia: str | None = None
    fonte: str = "UPLOAD"                  # CFTV | APP_CAMPO | UPLOAD | DRONE | VIDEO
    timestamp: str = field(default_factory=agora_iso)
    origem: str = ""                       # nome do arquivo, URL ou "video#frame123"

    def metadados(self) -> dict:
        return {"camera_id": self.camera_id, "km": self.km, "sentido": self.sentido, "rodovia": self.rodovia,
                "fonte": self.fonte, "arquivo": self.origem}


@dataclass
class Deteccao:
    classe: str
    confianca: float
    bbox_xyxy: list[float]
    modelo: str = ""
    track_id: int | None = None
    na_roi: bool | None = None             # None = câmera sem ROI cadastrada
    usada_em: str | None = None            # tipo de ocorrência que esta detecção sustentou
    ignorada: str | None = None            # motivo, se a regra descartou a detecção

    def dict(self) -> dict:
        return asdict(self)


@dataclass
class Candidato:
    """Um tipo de ocorrência avaliado pelas regras, com a evidência que o sustenta."""
    tipo: str
    severidade: str
    score: float
    score_cena: float = 0.0
    score_deteccao: float = 0.0
    limiar: float | None = None            # limiar próprio do tipo (se houver)
    confirmado_por_deteccao: bool = False
    motivos: list[str] = field(default_factory=list)


@dataclass
class Decisao:
    """Resposta da rotina: o operador deve ou não ser notificado?"""
    notificar_operador: bool
    tipo_sugerido: str
    severidade: str
    prioridade: int
    confianca: float
    score_ocorrencia: float
    limiar_aplicado: float
    tipos_secundarios: list[str] = field(default_factory=list)
    motivos: list[str] = field(default_factory=list)
    candidatos: list[Candidato] = field(default_factory=list)
    verificador_acionado: bool = False

    def dict(self) -> dict:
        d = asdict(self)
        d["candidatos"] = [asdict(c) for c in self.candidatos[:5]]
        return d


@dataclass
class ResultadoAnalise:
    analise_id: str
    notificar_operador: bool
    resumo: str
    decisao: Decisao
    frame: Frame
    deteccoes: list[Deteccao]
    cena: dict | None
    qualidade: dict
    latencia_ms: dict
    evento: dict | None = None             # evento candidato (só quando há o que notificar)
    duplicado_de: str | None = None        # alerta agrupado a um evento já aberto
    imagem_evidencia: np.ndarray | None = None

    def dict(self) -> dict:
        return {
            "analise_id": self.analise_id,
            "ocorrencia_detectada": self.decisao.notificar_operador,
            "notificar_operador": self.notificar_operador,
            "resumo": self.resumo,
            "decisao": self.decisao.dict(),
            "duplicado_de": self.duplicado_de,
            "evento": self.evento,
            "origem": self.frame.metadados(),
            "timestamp": self.frame.timestamp,
            "qualidade_imagem": self.qualidade,
            "cena": self.cena,
            "deteccoes": [d.dict() for d in self.deteccoes],
            "latencia_ms": self.latencia_ms,
        }
