"""Orquestra o fluxo completo da arquitetura para UMA imagem e responde se o operador deve ser notificado.

    Frame → pré-processamento → detector (YOLO11) [+ open-vocab] → classificador de cena (CLIP)
          → motor de regras (fusão, ROI, supressão, limiares) [→ verificador na zona cinzenta]
          → deduplicação → anonimização + evidência → evento PENDENTE_VALIDACAO → persistência

Dois campos respondem ao enunciado:
- `ocorrencia_detectada`: a imagem mostra uma possível ocorrência? (classificação)
- `notificar_operador`: é preciso abrir um alerta novo? (falso quando a ocorrência já tem alerta aberto: deduplicação)
"""
from __future__ import annotations

import logging
import time
import uuid
from pathlib import Path

import cv2
import numpy as np

from .captura import ler_imagem, montar_frame
from .cena import ClassificadorCena, prompts_da_config
from .config import Config, carregar_config
from .detectores import DetectorGroundingDINO, DetectorOpenVocab, DetectorYOLO
from .dominio import ResultadoAnalise
from .integracao import texto_alerta
from .pos_processamento import Anonimizador, desenhar_evidencia, montar_evento, novo_event_id
from .qualidade import pre_processar
from .regras import MotorRegras, roi_em_pixels
from .repositorio import Repositorio

log = logging.getLogger("visao.pipeline")


class PipelineVisao:
    def __init__(self, cfg: Config, *, detector=None, open_vocab=None, cena=None, verificador=None,
                 repositorio: Repositorio | None = None, anonimizador: Anonimizador | None = None):
        self.cfg = cfg
        self.detector = detector
        self.open_vocab = open_vocab
        self.cena = cena
        self.verificador = verificador
        self.repo = repositorio
        self.anonimizador = anonimizador
        self.motor = MotorRegras(cfg)
        self.pasta_evidencias = cfg.caminho("evidencias")

    # ------------------------------------------------------------------ construção
    @classmethod
    def do_arquivo_config(cls, caminho: str | Path | None = None, *, com_repositorio: bool = True, **sobrescritas) -> "PipelineVisao":
        cfg = carregar_config(caminho)
        return cls.construir(cfg, com_repositorio=com_repositorio, **sobrescritas)

    @classmethod
    def construir(cls, cfg: Config, *, com_repositorio: bool = True, **sobrescritas) -> "PipelineVisao":
        """Carrega os modelos habilitados na config. `sobrescritas` permite injetar componentes (testes)."""
        pesos = cfg.caminho("pesos")
        comp = {}
        d = cfg.secao("detector")
        if "detector" not in sobrescritas and d.get("habilitado", True):
            comp["detector"] = DetectorYOLO(d["nome"], pesos / d["pesos"], d.get("conf", 0.25), d.get("imgsz", 640))
        ov = cfg.secao("detector_open_vocab")
        if "open_vocab" not in sobrescritas and ov.get("habilitado"):
            comp["open_vocab"] = DetectorOpenVocab(ov["nome"], pesos / ov["pesos"], ov["vocabulario"], ov.get("conf", 0.25))
        c = cfg.secao("classificador_cena")
        if "cena" not in sobrescritas and c.get("habilitado", True):
            comp["cena"] = ClassificadorCena(c["nome"], pesos / c["pesos"], prompts_da_config(cfg.ocorrencias), c.get("escala_logit", 100))
        v = cfg.secao("verificador")
        if "verificador" not in sobrescritas and v.get("habilitado"):
            comp["verificador"] = DetectorGroundingDINO(v["nome"], v["model_id"], ov.get("vocabulario", []), v.get("conf", 0.35))
        if "repositorio" not in sobrescritas and com_repositorio:
            comp["repositorio"] = Repositorio(cfg.caminho("banco"))
        if "anonimizador" not in sobrescritas and cfg.secao("pos_processamento").get("anonimizar", True):
            comp["anonimizador"] = Anonimizador(pesos)
        comp.update(sobrescritas)
        return cls(cfg, **comp)

    def modelos(self) -> dict:
        return {"detector": getattr(self.detector, "nome", None), "open_vocab": getattr(self.open_vocab, "nome", None),
                "classificador_cena": getattr(self.cena, "nome", None), "verificador": getattr(self.verificador, "nome", None)}

    # ------------------------------------------------------------------ rotina principal
    def analisar(self, imagem: np.ndarray, camera_id: str | None = None, *, origem: str = "", timestamp: str | None = None,
                 fonte: str | None = None, km: float | None = None, sentido: str | None = None, rodovia: str | None = None,
                 persistir: bool = True, gerar_evidencia: bool = True) -> ResultadoAnalise:
        t = {"inicio": time.perf_counter()}
        lat = {}

        def marca(nome):
            agora = time.perf_counter()
            lat[nome] = round((agora - t.setdefault("ultimo", t["inicio"])) * 1000, 1)
            t["ultimo"] = agora

        camera = self.cfg.camera(camera_id)
        frame = montar_frame(imagem, camera, origem=origem, timestamp=timestamp, fonte=fonte, km=km, sentido=sentido, rodovia=rodovia)

        # 3.1 pré-processamento
        img, qualidade = pre_processar(frame.imagem, self.cfg.secao("pre_processamento"))
        h, w = img.shape[:2]
        marca("pre_processamento")

        # 3.2 detecção
        dets = self.detector.detectar(img) if self.detector else []
        if self.open_vocab:
            dets += self.open_vocab.detectar(img)
        marca("deteccao")

        # 3.4 classificação de cena
        cena = self.cena.classificar(img) if self.cena else None
        marca("classificacao_cena")

        # 3.5 regras + decisão
        decisao = self.motor.avaliar(dets, cena, camera, w, h)
        zona = float(self.cfg.decisao.get("zona_cinzenta", 1.0))
        if self.verificador and not decisao.notificar_operador and zona <= decisao.score_ocorrencia < self.motor.limiar_global:
            dets += self.verificador.detectar(img)
            decisao = self.motor.avaliar(dets, cena, camera, w, h)
            decisao.verificador_acionado = True
            decisao.motivos.append(f"zona cinzenta: verificador {self.verificador.nome} acionado")
        if qualidade["alertas"]:
            decisao.motivos.append("imagem " + ", ".join(qualidade["alertas"]).lower() +
                                   ("; realce CLAHE aplicado" if qualidade["realce_aplicado"] else ""))
        marca("regras")
        return self.finalizar(frame, img, dets, decisao, cena, qualidade, lat, t, persistir, gerar_evidencia)

    def finalizar(self, frame, img, dets, decisao, cena, qualidade, lat, t, persistir=True, gerar_evidencia=True) -> ResultadoAnalise:
        """Etapa 4 (pós-processamento) + persistência. Também usada pela regra de vídeo (veículo parado)."""
        def marca(nome):
            agora = time.perf_counter()
            lat[nome] = round((agora - t.setdefault("ultimo", t["inicio"])) * 1000, 1)
            t["ultimo"] = agora

        camera = self.cfg.camera(frame.camera_id)
        h, w = img.shape[:2]
        resultado = ResultadoAnalise(
            analise_id=f"an_{uuid.uuid4().hex[:12]}", notificar_operador=decisao.notificar_operador, resumo="",
            decisao=decisao, frame=frame, deteccoes=dets, cena=cena, qualidade=qualidade, latencia_ms=lat)

        roi = roi_em_pixels(camera, w, h)
        if gerar_evidencia:
            base = img
            if self.anonimizador:
                base, n_anon = self.anonimizador.aplicar(img, dets)
                qualidade["anonimizacao"] = n_anon
            resultado.imagem_evidencia = desenhar_evidencia(base, dets, decisao, frame, roi)

        if decisao.notificar_operador and persistir and self.repo:
            pos = self.cfg.secao("pos_processamento")
            dup = None
            if frame.fonte in ("CFTV", "VIDEO"):
                dup = self.repo.buscar_duplicado(frame.camera_id, decisao.tipo_sugerido, frame.timestamp,
                                                 pos.get("janela_dedup_s", 300), pos.get("janela_pos_descarte_s", 120))
            if dup:
                self.repo.agrupar(dup["event_id"], frame.timestamp)
                resultado.duplicado_de = dup["event_id"]
                resultado.notificar_operador = False
            else:
                event_id = novo_event_id(frame)
                marca("pos_processamento")
                lat["total"] = round((time.perf_counter() - t["inicio"]) * 1000, 1)
                evento = montar_evento(event_id, frame, decisao, dets, cena, qualidade, self.cfg, self.modelos(), lat)
                evento["texto_alerta"] = texto_alerta(evento, self.cfg.tipos)
                self._salvar_evidencias(evento, frame.imagem, resultado.imagem_evidencia, pos.get("salvar_original", True))
                self.repo.salvar_evento(evento)
                resultado.evento = evento

        if "pos_processamento" not in lat:
            marca("pos_processamento")
        lat["total"] = round((time.perf_counter() - t["inicio"]) * 1000, 1)
        resultado.resumo = self._resumo(resultado)
        if persistir and self.repo:
            self.repo.salvar_analise(self.serializar(resultado))
        return resultado

    def analisar_arquivo(self, caminho: str | Path, camera_id: str | None = None, **kw) -> ResultadoAnalise:
        return self.analisar(ler_imagem(caminho), camera_id, origem=Path(caminho).name, **kw)

    # ------------------------------------------------------------------ auxiliares
    def _salvar_evidencias(self, evento: dict, original: np.ndarray, anotada: np.ndarray | None, salvar_original: bool):
        pasta = self.pasta_evidencias / evento["event_id"]
        pasta.mkdir(parents=True, exist_ok=True)
        if anotada is not None:
            cv2.imwrite(str(pasta / "anotada.jpg"), anotada, [cv2.IMWRITE_JPEG_QUALITY, 88])
        if salvar_original:  # área restrita (LGPD): o operador só vê a versão anonimizada
            cv2.imwrite(str(pasta / "original.jpg"), original, [cv2.IMWRITE_JPEG_QUALITY, 92])
            evento["evidencias"]["arquivo_original"] = str((pasta / "original.jpg").relative_to(self.cfg.raiz)) \
                if pasta.is_relative_to(self.cfg.raiz) else str(pasta / "original.jpg")

    def caminho_evidencia(self, event_id: str) -> Path:
        return self.pasta_evidencias / event_id / "anotada.jpg"

    def _resumo(self, r: ResultadoAnalise) -> str:
        d = r.decisao
        if r.duplicado_de:
            return f"Ocorrência já notificada ({d.tipo_sugerido}): agrupada ao evento {r.duplicado_de}, sem novo alerta."
        if d.notificar_operador:
            falado = self.cfg.tipos.get(d.tipo_sugerido, {}).get("texto_voz", d.tipo_sugerido.replace("_", " ").lower())
            return f"NOTIFICAR operador: {falado} (severidade {d.severidade}, score {d.score_ocorrencia:.2f})."
        return f"Não notificar: nenhuma ocorrência relevante (score {d.score_ocorrencia:.2f} < {d.limiar_aplicado:.2f})."

    @staticmethod
    def serializar(r: ResultadoAnalise) -> dict:
        out = r.dict()
        out["texto_alerta"] = (r.evento or {}).get("texto_alerta")
        return out
