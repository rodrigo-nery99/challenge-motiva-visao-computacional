"""Componentes falsos: os testes validam regras, persistência e API sem baixar pesos de modelos."""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from visao_motiva.cena import NORMAL  # noqa: E402
from visao_motiva.config import carregar_config  # noqa: E402
from visao_motiva.dominio import Deteccao  # noqa: E402
from visao_motiva.pipeline import PipelineVisao  # noqa: E402
from visao_motiva.repositorio import Repositorio  # noqa: E402


class DetectorFalso:
    nome = "detector-falso"

    def __init__(self, dets=None):
        self.dets = dets or []

    def detectar(self, img):
        return [Deteccao(d.classe, d.confianca, list(d.bbox_xyxy), modelo=self.nome) for d in self.dets]


class CenaFalsa:
    nome = "cena-falsa"

    def __init__(self, probs=None):
        self.probs = probs or {NORMAL: 1.0}

    def classificar(self, img):
        p = dict(self.probs)
        return {"modelo": self.nome, "probabilidades": p,
                "top": [{"tipo": t, "prob": v} for t, v in sorted(p.items(), key=lambda kv: -kv[1])[:3]]}


def det(classe, conf, bbox):
    return Deteccao(classe, conf, bbox)


@pytest.fixture
def cfg(tmp_path):
    c = carregar_config()
    c.geral["arquivos"] = {**c.geral["arquivos"], "banco": str(tmp_path / "t.db"), "evidencias": str(tmp_path / "evid")}
    return c


@pytest.fixture
def imagem():
    rng = np.random.default_rng(0)
    return rng.integers(60, 200, (480, 640, 3), dtype=np.uint8)


@pytest.fixture
def fabrica(cfg):
    """fabrica(dets, probs) → PipelineVisao com componentes falsos e banco temporário."""
    def _f(dets=None, probs=None, repo=True):
        return PipelineVisao(cfg, detector=DetectorFalso(dets), cena=CenaFalsa(probs),
                             repositorio=Repositorio(cfg.caminho("banco")) if repo else None, anonimizador=None)
    return _f
