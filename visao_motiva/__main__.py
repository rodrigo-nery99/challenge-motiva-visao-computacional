"""Linha de comando do serviço de visão.

    python -m visao_motiva analisar dados/sprint1/incendio_veiculo.jpg --camera CAM-042
    python -m visao_motiva analisar dados/sprint1/*.jpg --json
    python -m visao_motiva servir --porta 8000
    python -m visao_motiva analisar-video dados/sprint1/video_cruzamento_demo.webm --camera CAM-DEMO-CRUZAMENTO --limiar-parado 10
    python -m visao_motiva eventos
    python -m visao_motiva validar <event_id> --operador op-0042 --decisao CONFIRMAR
"""
from __future__ import annotations

import argparse
import json
import logging
import sys
import warnings
from pathlib import Path

import cv2


def _pipeline(args, **kw):
    from .pipeline import PipelineVisao
    return PipelineVisao.do_arquivo_config(args.config, **kw)


def cmd_analisar(args):
    pipe = _pipeline(args, com_repositorio=not args.sem_banco)
    saida = Path(args.evidencias) if args.evidencias else None
    if saida:
        saida.mkdir(parents=True, exist_ok=True)
    for arq in args.imagens:
        r = pipe.analisar_arquivo(arq, args.camera)
        if args.json:
            print(json.dumps(pipe.serializar(r), ensure_ascii=False, indent=2, default=str))
        else:
            d = r.decisao
            print(f"\n{Path(arq).name}")
            print(f"  ocorrência detectada : {'SIM' if d.notificar_operador else 'NÃO'}")
            print(f"  notificar operador   : {'SIM' if r.notificar_operador else 'NÃO'}"
                  + (f" (já existe o alerta {r.duplicado_de})" if r.duplicado_de else ""))
            if d.notificar_operador:
                print(f"  tipo sugerido        : {d.tipo_sugerido} · severidade {d.severidade} · prioridade {d.prioridade}"
                      + (f" · secundários {', '.join(d.tipos_secundarios)}" if d.tipos_secundarios else ""))
            print(f"  score de ocorrência  : {d.score_ocorrencia:.2f} (limiar {d.limiar_aplicado:.2f})")
            for m in d.motivos[:5]:
                print(f"    · {m}")
            if r.evento:
                print(f"  evento               : {r.evento['event_id']} ({r.evento['status']})")
                print(f"  texto para voz       : {r.evento['texto_alerta']}")
            print(f"  latência             : {r.latencia_ms['total']:.0f} ms")
        if saida and r.imagem_evidencia is not None:
            cv2.imwrite(str(saida / f"{Path(arq).stem}_evidencia.jpg"), r.imagem_evidencia)


def cmd_servir(args):
    import os
    import uvicorn
    if args.config:
        os.environ["VISAO_CONFIG"] = str(Path(args.config).resolve())
    from .api import criar_app
    uvicorn.run(criar_app(config=args.config), host=args.host, port=args.porta)


def cmd_video(args):
    from .rastreamento import detectar_veiculos_parados
    pipe = _pipeline(args, com_repositorio=not args.sem_banco)
    res = detectar_veiculos_parados(pipe, args.video, args.camera, fps_amostragem=args.fps, limiar_s=args.limiar_parado,
                                    max_frames=args.max_frames)
    print(f"{len(res)} alerta(s) de VEICULO_PARADO")
    for r in res:
        print(f"  · {r.resumo}  [{'; '.join(r.decisao.motivos[:1])}]")
        if r.evento:
            print(f"    evento {r.evento['event_id']} · {r.evento['texto_alerta']}")
        if args.evidencias and r.imagem_evidencia is not None:
            Path(args.evidencias).mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(Path(args.evidencias) / f"veiculo_parado_id{r.qualidade['track_id']}.jpg"), r.imagem_evidencia)


def cmd_eventos(args):
    from .config import carregar_config
    from .repositorio import Repositorio
    repo = Repositorio(carregar_config(args.config).caminho("banco"))
    for e in repo.listar_eventos(args.status or None, limite=args.limite):
        print(f"{e['event_id']:48s} {e['status']:20s} P{e['prioridade']} {e['tipo_sugerido']:26s} "
              f"{e['confianca']:.2f}  {e['origem']['camera_id']}")


def cmd_validar(args):
    from .config import carregar_config
    from .repositorio import Repositorio
    repo = Repositorio(carregar_config(args.config).caminho("banco"))
    ev = repo.validar(args.event_id, args.operador, args.decisao, args.corrigido_para, args.observacao)
    print(f"{ev['event_id']} → {ev['status']} · gravado no sistema de ocorrências: {ev['gravado_no_sistema_de_ocorrencias']}")


def main(argv=None):
    warnings.filterwarnings("ignore")
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    ap = argparse.ArgumentParser(prog="python -m visao_motiva", description="Serviço de visão — protótipo Sprint 2 (Motiva)")
    ap.add_argument("--config", default=None, help="caminho do config.yaml (padrão: config/config.yaml)")
    sub = ap.add_subparsers(dest="cmd", required=True)

    a = sub.add_parser("analisar", help="analisa uma ou mais imagens")
    a.add_argument("imagens", nargs="+")
    a.add_argument("--camera", default=None, help="camera_id cadastrado (ex.: CAM-042); vazio = upload avulso")
    a.add_argument("--json", action="store_true", help="imprime o resultado completo em JSON")
    a.add_argument("--evidencias", default=None, help="pasta para salvar a imagem anotada de cada análise")
    a.add_argument("--sem-banco", action="store_true", help="não grava eventos no SQLite")
    a.set_defaults(f=cmd_analisar)

    s = sub.add_parser("servir", help="sobe a API REST + WebSocket")
    s.add_argument("--host", default="0.0.0.0")
    s.add_argument("--porta", type=int, default=8000)
    s.set_defaults(f=cmd_servir)

    v = sub.add_parser("analisar-video", help="regra de veículo parado em vídeo/RTSP")
    v.add_argument("video")
    v.add_argument("--camera", required=True)
    v.add_argument("--fps", type=float, default=2)
    v.add_argument("--limiar-parado", type=float, default=None, help="segundos (padrão: o da câmera, ou 60)")
    v.add_argument("--max-frames", type=int, default=None)
    v.add_argument("--evidencias", default=None)
    v.add_argument("--sem-banco", action="store_true")
    v.set_defaults(f=cmd_video)

    e = sub.add_parser("eventos", help="lista a fila de eventos")
    e.add_argument("--status", default="PENDENTE_VALIDACAO")
    e.add_argument("--limite", type=int, default=30)
    e.set_defaults(f=cmd_eventos)

    val = sub.add_parser("validar", help="registra a decisão do operador (Human-in-the-Loop)")
    val.add_argument("event_id")
    val.add_argument("--operador", required=True)
    val.add_argument("--decisao", required=True, choices=["CONFIRMAR", "CORRIGIR", "DESCARTAR"])
    val.add_argument("--corrigido-para", default=None)
    val.add_argument("--observacao", default=None)
    val.set_defaults(f=cmd_validar)

    args = ap.parse_args(argv)
    args.f(args)


if __name__ == "__main__":
    sys.exit(main())
