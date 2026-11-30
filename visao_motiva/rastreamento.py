"""Regra temporal de VEICULO_PARADO em vídeo ou stream RTSP (evolução da seção 7 da PoC da Sprint 1).

Melhorias pedidas no relatório da Sprint 1 e implementadas aqui:
1. Zona de interesse: só conta veículo cujo ponto de contato com o chão está dentro da ROI da pista da câmera.
2. Limiar configurável por câmera (`limiar_parado_s` em cameras.yaml; ex.: 60 s em produção).
3. Deslocamento relativo ao tamanho da caixa (um carro longe da câmera "anda" menos pixels).
4. Caixas cortadas pela borda do quadro são ignoradas (o centro delas se move mesmo com o veículo parado).
Cada alerta passa pelo mesmo pós-processamento das imagens: evento PENDENTE_VALIDACAO, deduplicação, evidência.
"""
from __future__ import annotations

import time

import numpy as np

from .captura import capturar_frames_video, montar_frame
from .dominio import Decisao
from .regras import ponto_na_roi, roi_em_pixels

VEICULOS = {"car", "truck", "bus", "motorcycle"}


def detectar_veiculos_parados(pipe, fonte: str, camera_id: str, *, fps_amostragem: float = 2, limiar_s: float | None = None,
                              desloc_rel: float = 0.15, max_frames: int | None = None, persistir: bool = True) -> list:
    """Devolve a lista de ResultadoAnalise gerados (um por veículo que passou do limiar)."""
    if pipe.detector is None:
        raise RuntimeError("a regra de veículo parado precisa do detector principal (YOLO) habilitado")
    camera = pipe.cfg.camera(camera_id)
    limiar_s = limiar_s or camera.limiar_parado_s or 60
    tcfg = pipe.cfg.tipos["VEICULO_PARADO"]
    historico: dict[int, list] = {}
    alertados: set[int] = set()
    resultados = []
    pipe.detector.reiniciar_rastreador()
    for idx, seg, img in capturar_frames_video(fonte, fps_amostragem, max_frames):
        dets = pipe.detector.rastrear(img)
        roi = roi_em_pixels(camera, img.shape[1], img.shape[0])
        for d in dets:
            if d.track_id is None or d.classe not in VEICULOS:
                continue
            x1, _, x2, y2 = d.bbox_xyxy
            if x1 <= 2 or x2 >= img.shape[1] - 2 or y2 >= img.shape[0] - 2:
                continue                                   # cortado pela borda: o centro "anda" mesmo parado
            d.track_id = int(d.track_id)
            if roi is not None:
                d.na_roi = ponto_na_roi(roi, d.bbox_xyxy)
                if not d.na_roi:
                    continue
            cx, cy = (d.bbox_xyxy[0] + d.bbox_xyxy[2]) / 2, (d.bbox_xyxy[1] + d.bbox_xyxy[3]) / 2
            alt = d.bbox_xyxy[3] - d.bbox_xyxy[1]
            h = historico.setdefault(d.track_id, [])
            h.append((seg, cx, cy))
            t0, x0, y0 = h[0]
            if np.hypot(cx - x0, cy - y0) > max(4.0, desloc_rel * alt):
                historico[d.track_id] = [h[-1]]                       # andou: reinicia a contagem
                continue
            parado_s = seg - t0
            if parado_s >= limiar_s and d.track_id not in alertados:
                alertados.add(d.track_id)
                d.usada_em = "VEICULO_PARADO"
                frame = montar_frame(img, camera, origem=f"{fonte}#frame{idx}", fonte="VIDEO")
                decisao = Decisao(
                    notificar_operador=True, tipo_sugerido="VEICULO_PARADO", severidade=tcfg["severidade"],
                    prioridade=pipe.cfg.prioridade(tcfg["severidade"]), confianca=round(d.confianca, 3),
                    score_ocorrencia=round(d.confianca, 3), limiar_aplicado=float(limiar_s),
                    motivos=[f"rastreador ByteTrack: '{d.classe}' ID {d.track_id} parado há {parado_s:.0f} s "
                             f"(limiar {limiar_s:.0f} s)" + (" dentro da ROI da pista" if roi is not None else ""),
                             f"deslocamento < {desloc_rel:.0%} da altura da caixa desde t={t0:.1f} s do vídeo"])
                qualidade = {"alertas": [], "realce_aplicado": False, "largura": img.shape[1], "altura": img.shape[0],
                             "tempo_parado_s": round(parado_s, 1), "track_id": d.track_id}
                t = {"inicio": time.perf_counter()}
                resultados.append(pipe.finalizar(frame, img, dets, decisao, None, qualidade, {}, t, persistir=persistir))
    return resultados
