"""Etapa 3.4/3.5 — regras + decisão: "o operador deve ser notificado de uma possível ocorrência?"

Entrada: detecções (YOLO e, se houver, open-vocabulary/verificador), probabilidades da cena (CLIP) e a câmera (ROI).
Saída: `Decisao` com tipo sugerido, severidade, prioridade, score e os MOTIVOS em texto (explicável para o operador).

Regras, nesta ordem, para cada tipo de ocorrência de ocorrencias.yaml:
1. Filtra as detecções-gatilho do tipo: confiança mínima, ROI da pista (se a câmera tiver) e supressão
   (ex.: "dog" dentro da caixa de um carro = falso positivo típico, visto na Sprint 1).
2. `requer_roi`: sem ROI cadastrada a detecção não vale (não dá para dizer que a pessoa está NA pista).
3. `requer_deteccao`: o tipo só é sugerido se o detector confirmar o objeto; sem confirmação, só uma fração
   (`peso_sem_confirmacao`) da probabilidade entra no score como "anomalia genérica".
4. Fusão por OU probabilístico: s = 1 - (1 - peso_cena * p_cena) * (1 - peso_det * conf_det).
5. Score de ocorrência da imagem = 1 - (1 - soma das p_cena válidas) * Π(1 - peso_det * conf_det).
6. Notifica se score >= limiar_global, ou se algum tipo passar do próprio `limiar_notificacao`.
   O tipo sugerido é o mais severo entre os que passaram; os demais viram tipos secundários.
"""
from __future__ import annotations

import cv2
import numpy as np

from .cena import NORMAL
from .config import Camera, Config
from .dominio import Candidato, Decisao, Deteccao


def _pct(x: float) -> str:
    return f"{100 * x:.0f}%"


def _area(b) -> float:
    return max(b[2] - b[0], 0) * max(b[3] - b[1], 0)


def _fracao_dentro(a, b) -> float:
    """Fração da área da caixa `a` que está dentro da caixa `b`."""
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    return ix * iy / (_area(a) or 1.0)


def roi_em_pixels(camera: Camera, largura: int, altura: int) -> np.ndarray | None:
    if not camera.roi_pista:
        return None
    return (np.array(camera.roi_pista, dtype=np.float32) * [largura, altura]).astype(np.float32)


def ponto_na_roi(roi: np.ndarray, bbox) -> bool:
    """Usa o ponto de contato com o chão (centro da base da caixa): é ele que diz se o objeto está na pista."""
    x, y = (bbox[0] + bbox[2]) / 2, bbox[3]
    return cv2.pointPolygonTest(roi.reshape(-1, 1, 2), (float(x), float(y)), False) >= 0


class MotorRegras:
    def __init__(self, cfg: Config):
        self.cfg = cfg
        d = cfg.decisao
        self.limiar_global = float(d["limiar_global"])
        self.limiar_secundario = float(d.get("limiar_secundario", 0.2))
        self.peso_cena = float(d.get("peso_cena", 1.0))
        self.peso_det = float(d.get("peso_deteccao", 0.9))
        self.peso_sem_conf = float(d.get("peso_sem_confirmacao", 0.0))
        self.tipos = {t: c for t, c in cfg.tipos.items() if not c.get("somente_video")}

    # ------------------------------------------------------------------
    def _gatilhos(self, tipo: str, tcfg: dict, dets: list[Deteccao], roi) -> tuple[list[Deteccao], list[str]]:
        dcfg = tcfg.get("deteccao") or {}
        classes = set(dcfg.get("classes", []))
        if not classes:
            return [], []
        conf_min = float(dcfg.get("conf_min", 0.3))
        suprimir = set(dcfg.get("suprimir_dentro_de", []))
        validas, motivos = [], []
        for d in dets:
            if d.classe not in classes:
                continue
            if d.confianca < conf_min:
                d.ignorada = d.ignorada or f"confiança {d.confianca:.2f} < {conf_min:.2f}"
                continue
            if dcfg.get("requer_roi") and roi is None:
                d.ignorada = "câmera sem ROI da pista cadastrada"
                motivos.append(f"{d.classe} ({d.confianca:.2f}) ignorado: câmera sem ROI da pista, não dá para afirmar que está na via")
                continue
            if roi is not None and d.na_roi is False:
                d.ignorada = "fora da ROI da pista"
                motivos.append(f"{d.classe} ({d.confianca:.2f}) ignorado: fora da ROI da pista")
                continue
            contem = next((o for o in dets if o is not d and o.classe in suprimir and _area(o.bbox_xyxy) > _area(d.bbox_xyxy)
                           and _fracao_dentro(d.bbox_xyxy, o.bbox_xyxy) >= 0.6), None)
            if contem is not None:
                d.ignorada = f"dentro da caixa de um '{contem.classe}'"
                motivos.append(f"{d.classe} ({d.confianca:.2f}) ignorado: está dentro da caixa de um '{contem.classe}' (falso positivo típico)")
                continue
            d.usada_em = tipo
            validas.append(d)
        return validas, motivos

    # ------------------------------------------------------------------
    def avaliar(self, dets: list[Deteccao], cena: dict | None, camera: Camera, largura: int, altura: int) -> Decisao:
        roi = roi_em_pixels(camera, largura, altura)
        if roi is not None:
            for d in dets:
                d.na_roi = ponto_na_roi(roi, d.bbox_xyxy)
        probs = (cena or {}).get("probabilidades", {})

        candidatos: list[Candidato] = []
        motivos_gerais: list[str] = []
        soma_cena = 0.0
        prod_det = 1.0
        for tipo, tcfg in self.tipos.items():
            validas, motivos = self._gatilhos(tipo, tcfg, dets, roi)
            s_det = max((d.confianca for d in validas), default=0.0)
            p_cena = float(probs.get(tipo, 0.0))
            confirmado = bool(validas)
            if tcfg.get("requer_deteccao") and not confirmado:
                # O tipo não é sugerido sem o objeto, mas parte da massa conta como "algo anormal na cena"
                # (ex.: moto caída que o CLIP confunde com animal). Peso calibrado: decisao.peso_sem_confirmacao.
                if p_cena >= self.limiar_secundario:
                    motivos.append(f"cena sugere '{tipo}' ({_pct(p_cena)}), mas o detector não confirmou: "
                                   f"conta só {_pct(self.peso_sem_conf)} disso como anomalia genérica")
                soma_cena += self.peso_sem_conf * p_cena
                p_cena_valida = 0.0
            else:
                p_cena_valida = p_cena
            soma_cena += p_cena_valida
            prod_det *= 1 - self.peso_det * s_det
            score = 1 - (1 - self.peso_cena * p_cena_valida) * (1 - self.peso_det * s_det)
            if p_cena_valida >= 0.05:
                motivos.insert(0, f"classificador de cena: {_pct(p_cena_valida)} para '{tipo}'")
            if validas:
                melhor = max(validas, key=lambda d: d.confianca)
                onde = " dentro da ROI da pista" if melhor.na_roi else ""
                motivos.insert(0, f"detector {melhor.modelo}: {len(validas)}x '{melhor.classe}' (máx. {melhor.confianca:.2f}){onde}")
            candidatos.append(Candidato(
                tipo=tipo, severidade=tcfg.get("severidade", "MEDIA"), score=round(score, 4),
                score_cena=round(p_cena_valida, 4), score_deteccao=round(s_det, 4),
                limiar=tcfg.get("limiar_notificacao"), confirmado_por_deteccao=confirmado, motivos=motivos))

        score_ocorrencia = 1 - (1 - min(soma_cena, 1.0)) * prod_det
        candidatos.sort(key=lambda c: -c.score)

        def passou(c: Candidato) -> bool:
            return c.score >= (c.limiar if c.limiar is not None else self.limiar_global)

        fortes = [c for c in candidatos if passou(c)]
        notificar = score_ocorrencia >= self.limiar_global or any(c.limiar is not None for c in fortes)

        if cena:
            motivos_gerais.append(f"cena normal: {_pct(probs.get(NORMAL, 0.0))}")
        if notificar:
            principal = min(fortes, key=lambda c: (self.cfg.prioridade(c.severidade), -c.score)) if fortes else candidatos[0]
            limiar = principal.limiar if (principal.limiar is not None and principal in fortes
                                          and score_ocorrencia < self.limiar_global) else self.limiar_global
            secundarios = [c.tipo for c in candidatos if c is not principal and c.score >= self.limiar_secundario]
            motivos = principal.motivos + motivos_gerais + [
                f"score de ocorrência {score_ocorrencia:.2f} (limiar {limiar:.2f}) → NOTIFICAR operador"]
            return Decisao(True, principal.tipo, principal.severidade, self.cfg.prioridade(principal.severidade),
                           round(principal.score, 3), round(score_ocorrencia, 3), limiar, secundarios, motivos, candidatos)

        motivos = motivos_gerais + [m for c in candidatos[:2] for m in c.motivos] + [
            f"score de ocorrência {score_ocorrencia:.2f} < limiar {self.limiar_global:.2f} → não notificar"]
        return Decisao(False, NORMAL, "NENHUMA", 9, round(1 - score_ocorrencia, 3), round(score_ocorrencia, 3),
                       self.limiar_global, [c.tipo for c in candidatos if c.score >= self.limiar_secundario], motivos, candidatos)
