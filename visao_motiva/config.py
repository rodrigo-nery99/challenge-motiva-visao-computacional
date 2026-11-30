"""Carrega config.yaml, ocorrencias.yaml e cameras.yaml e resolve caminhos relativos à raiz do projeto."""
from __future__ import annotations

import copy
import os
from dataclasses import dataclass, field
from pathlib import Path

import yaml

RAIZ_PROJETO = Path(__file__).resolve().parents[1]
CONFIG_PADRAO = RAIZ_PROJETO / "config" / "config.yaml"


def _ler_yaml(caminho: Path) -> dict:
    with open(caminho, encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def resolver(caminho: str | Path, base: Path = RAIZ_PROJETO) -> Path:
    p = Path(caminho)
    return p if p.is_absolute() else (base / p)


@dataclass
class Camera:
    camera_id: str
    rodovia: str | None = None
    km: float | None = None
    sentido: str | None = None
    descricao: str = ""
    roi_pista: list[list[float]] | None = None   # polígono normalizado [[x, y], ...]
    limiar_parado_s: float | None = None
    cadastrada: bool = True                       # False = upload avulso (app de campo / manual)


@dataclass
class Config:
    geral: dict
    ocorrencias: dict
    cameras: dict[str, Camera] = field(default_factory=dict)
    raiz: Path = RAIZ_PROJETO

    # ---- atalhos ----
    def secao(self, nome: str) -> dict:
        return self.geral.get(nome, {}) or {}

    def caminho(self, chave: str) -> Path:
        return resolver(self.geral["arquivos"][chave], self.raiz)

    @property
    def tipos(self) -> dict:
        return self.ocorrencias["ocorrencias"]

    @property
    def decisao(self) -> dict:
        return self.ocorrencias["decisao"]

    def severidade(self, tipo: str) -> str:
        return self.tipos.get(tipo, {}).get("severidade", "MEDIA")

    def prioridade(self, severidade: str) -> int:
        return int(self.ocorrencias["severidades"].get(severidade, 3))

    def camera(self, camera_id: str | None) -> Camera:
        if camera_id and camera_id in self.cameras:
            return self.cameras[camera_id]
        return Camera(camera_id=camera_id or "UPLOAD", cadastrada=False)

    def copia(self) -> "Config":
        return copy.deepcopy(self)


def carregar_config(caminho: str | Path | None = None) -> Config:
    """Lê a configuração. Ordem: argumento → variável VISAO_CONFIG → config/config.yaml."""
    caminho = Path(caminho or os.environ.get("VISAO_CONFIG") or CONFIG_PADRAO).resolve()
    raiz = caminho.parent.parent if caminho.parent.name == "config" else RAIZ_PROJETO
    geral = _ler_yaml(caminho)
    ocorr = _ler_yaml(resolver(geral["arquivos"]["ocorrencias"], raiz))
    cams_raw = _ler_yaml(resolver(geral["arquivos"]["cameras"], raiz)).get("cameras", {}) or {}
    cameras = {cid: Camera(camera_id=cid, **(dados or {})) for cid, dados in cams_raw.items()}
    return Config(geral=geral, ocorrencias=ocorr, cameras=cameras, raiz=raiz)
