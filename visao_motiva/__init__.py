"""Módulo de Visão Computacional da Plataforma de Operações Rodoviárias (Motiva) — protótipo da Sprint 2.

Fluxo (mesmo da arquitetura da Sprint 1):
    captura → pré-processamento → detecção + classificação de cena → regras/decisão
    → pós-processamento (evento, deduplicação, anonimização) → integração (API, WebSocket, LLM, Voz)
    → validação humana (Human-in-the-Loop).

Uso rápido:
    from visao_motiva.pipeline import PipelineVisao
    pipe = PipelineVisao.do_arquivo_config("config/config.yaml")
    resultado = pipe.analisar_arquivo("dados/sprint1/incendio_veiculo.jpg", camera_id="CAM-042")
    print(resultado.notificar_operador, resultado.decisao.tipo_sugerido)
"""

__version__ = "0.2.0"
