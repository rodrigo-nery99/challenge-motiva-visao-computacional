"""API REST + WebSocket do serviço de visão (etapa 4/5 da arquitetura).

Suba com:  python -m visao_motiva servir      (documentação interativa em http://localhost:8000/docs)

Principais rotas
- POST /v1/analises                 envia UMA imagem → responde se o operador deve ser notificado
- POST /v1/analises/base64          mesmo, com a imagem em base64 dentro de um JSON (integração entre módulos)
- GET  /v1/eventos                  fila de alertas (por padrão os PENDENTE_VALIDACAO, mais urgentes primeiro)
- GET  /v1/eventos/{id}             evento candidato completo (JSON do contrato da Sprint 1)
- GET  /v1/eventos/{id}/evidencia   imagem anotada e anonimizada (o que o operador vê)
- GET  /v1/eventos/{id}/llm         payload pronto para o módulo LLM
- POST /v1/eventos/{id}/validacao   Human-in-the-Loop: CONFIRMAR / CORRIGIR / DESCARTAR
- GET  /v1/ocorrencias              ocorrências gravadas em definitivo (só após validação)
- GET  /v1/metricas                 taxa de aceitação, falsos positivos por câmera, latência
- GET  /v1/feedback/rotulos         decisões do operador como rótulos para retreino
- WS   /v1/alertas                  alertas novos em tempo real (Front-End do CCO)
"""
from __future__ import annotations

import base64
import binascii
import logging
from contextlib import asynccontextmanager
from typing import Literal

from fastapi import FastAPI, File, Form, HTTPException, Query, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from . import __version__
from .captura import ImagemInvalida, decodificar_imagem
from .integracao import Publicador, payload_llm
from .pipeline import PipelineVisao
from .repositorio import EventoJaValidado, EventoNaoEncontrado

log = logging.getLogger("visao.api")
MAX_MB = 15


class ValidacaoIn(BaseModel):
    operador_id: str = Field(..., examples=["op-0042"])
    decisao: Literal["CONFIRMAR", "CORRIGIR", "DESCARTAR"]
    corrigido_para: str | None = Field(None, description="Tipo correto quando decisao=CORRIGIR", examples=["POSSIVEL_ACIDENTE"])
    observacao: str | None = None


class AnaliseBase64In(BaseModel):
    imagem_base64: str
    camera_id: str | None = None
    timestamp: str | None = None
    fonte: str | None = None
    km: float | None = None
    sentido: str | None = None
    rodovia: str | None = None
    origem: str = "base64"


def criar_app(pipeline: PipelineVisao | None = None, config: str | None = None) -> FastAPI:
    estado: dict = {}

    @asynccontextmanager
    async def ciclo_de_vida(app: FastAPI):
        estado["pipe"] = pipeline or PipelineVisao.do_arquivo_config(config)  # carrega os modelos uma vez só
        estado["pub"] = Publicador(estado["pipe"].cfg.secao("integracao").get("webhook_url"))
        yield

    app = FastAPI(title="Motiva · Serviço de Visão Computacional", version=__version__, lifespan=ciclo_de_vida,
                  description="Protótipo da Sprint 2: recebe uma imagem e informa se o operador do CCO deve ser notificado "
                              "de uma possível ocorrência. Nada é gravado como ocorrência sem validação humana.")

    def pipe() -> PipelineVisao:
        return estado["pipe"]

    def repo():
        if pipe().repo is None:
            raise HTTPException(503, "repositório desabilitado")
        return pipe().repo

    async def _processar(dados: bytes, **meta) -> dict:
        if len(dados) > MAX_MB * 1024 * 1024:
            raise HTTPException(413, f"imagem maior que {MAX_MB} MB")
        try:
            img = decodificar_imagem(dados)
        except ImagemInvalida as e:
            raise HTTPException(422, str(e))
        r = await run_in_threadpool(lambda: pipe().analisar(img, **meta))
        saida = PipelineVisao.serializar(r)
        if r.notificar_operador and r.evento:
            await estado["pub"].publicar({"tipo_mensagem": "NOVO_ALERTA", "evento": r.evento,
                                          "texto_alerta": r.evento.get("texto_alerta"), "payload_llm": payload_llm(r.evento)})
        elif r.duplicado_de:
            await estado["pub"].publicar({"tipo_mensagem": "ALERTA_ATUALIZADO", "event_id": r.duplicado_de})
        return saida

    # ---------------------------------------------------------------- saúde
    @app.get("/health", tags=["sistema"])
    def saude():
        return {"status": "ok", "versao": __version__, "modelos": pipe().modelos()}

    @app.get("/v1/config", tags=["sistema"])
    def configuracao():
        cfg = pipe().cfg
        return {"versao_regras": cfg.ocorrencias.get("versao"), "decisao": cfg.decisao, "modelos": pipe().modelos(),
                "ocorrencias": {t: {k: v for k, v in c.items() if k not in ("cena",)} for t, c in cfg.tipos.items()},
                "cameras": {c.camera_id: {"rodovia": c.rodovia, "km": c.km, "sentido": c.sentido, "tem_roi": bool(c.roi_pista)}
                            for c in cfg.cameras.values()}}

    # ---------------------------------------------------------------- análise
    @app.post("/v1/analises", tags=["análise"], summary="Analisa uma imagem e diz se o operador deve ser notificado")
    async def analisar(imagem: UploadFile = File(..., description="JPG/PNG"),
                       camera_id: str | None = Form(None, description="ex.: CAM-042 (cadastrada) ou vazio para upload avulso"),
                       timestamp: str | None = Form(None, description="ISO 8601; padrão = agora"),
                       fonte: str | None = Form(None, description="CFTV | APP_CAMPO | UPLOAD | DRONE"),
                       km: float | None = Form(None), sentido: str | None = Form(None), rodovia: str | None = Form(None)):
        dados = await imagem.read()
        return await _processar(dados, camera_id=camera_id or None, origem=imagem.filename or "upload", timestamp=timestamp,
                                fonte=fonte, km=km, sentido=sentido, rodovia=rodovia)

    @app.post("/v1/analises/base64", tags=["análise"])
    async def analisar_base64(corpo: AnaliseBase64In):
        try:
            dados = base64.b64decode(corpo.imagem_base64.split(",")[-1], validate=True)
        except (binascii.Error, ValueError):
            raise HTTPException(422, "imagem_base64 inválida")
        meta = corpo.model_dump(exclude={"imagem_base64"})
        return await _processar(dados, **meta)

    # ---------------------------------------------------------------- eventos e Human-in-the-Loop
    @app.get("/v1/eventos", tags=["eventos"])
    def listar(status: str | None = Query("PENDENTE_VALIDACAO", description="vazio = todos"), camera_id: str | None = None,
               limite: int = Query(50, ge=1, le=500)):
        return repo().listar_eventos(status or None, camera_id, limite)

    @app.get("/v1/eventos/{event_id}", tags=["eventos"])
    def obter(event_id: str):
        try:
            return repo().obter_evento(event_id)
        except EventoNaoEncontrado:
            raise HTTPException(404, "evento não encontrado")

    @app.get("/v1/eventos/{event_id}/evidencia", tags=["eventos"], response_class=FileResponse)
    def evidencia(event_id: str):
        arq = pipe().caminho_evidencia(event_id)
        if not arq.exists():
            raise HTTPException(404, "evidência não encontrada")
        return FileResponse(arq, media_type="image/jpeg")

    @app.get("/v1/eventos/{event_id}/llm", tags=["eventos"])
    def para_llm(event_id: str):
        return payload_llm(obter(event_id))

    @app.post("/v1/eventos/{event_id}/validacao", tags=["eventos"], summary="Decisão do operador (Human-in-the-Loop)")
    async def validar(event_id: str, v: ValidacaoIn):
        if v.decisao == "CORRIGIR" and v.corrigido_para and v.corrigido_para not in {*pipe().cfg.tipos, "SEM_OCORRENCIA"}:
            raise HTTPException(422, f"tipo desconhecido: {v.corrigido_para}")
        try:
            ev = repo().validar(event_id, v.operador_id, v.decisao, v.corrigido_para, v.observacao)
        except EventoNaoEncontrado:
            raise HTTPException(404, "evento não encontrado")
        except EventoJaValidado as e:
            raise HTTPException(409, str(e))
        except ValueError as e:
            raise HTTPException(422, str(e))
        await estado["pub"].publicar({"tipo_mensagem": "EVENTO_VALIDADO", "event_id": event_id, "status": ev["status"]})
        return ev

    @app.get("/v1/ocorrencias", tags=["eventos"], summary="Sistema de ocorrências (só registros validados)")
    def ocorrencias(limite: int = Query(50, ge=1, le=500)):
        return repo().ocorrencias_registradas(limite)

    # ---------------------------------------------------------------- métricas e MLOps
    @app.get("/v1/metricas", tags=["métricas"])
    def metricas():
        return repo().metricas()

    @app.get("/v1/feedback/rotulos", tags=["métricas"], summary="Decisões do operador exportadas como rótulos")
    def rotulos():
        return repo().rotulos_feedback()

    # ---------------------------------------------------------------- tempo real
    @app.websocket("/v1/alertas")
    async def alertas(ws: WebSocket):
        await estado["pub"].conectar(ws)
        try:
            while True:
                await ws.receive_text()  # mantém a conexão; o servidor só envia
        except WebSocketDisconnect:
            estado["pub"].desconectar(ws)

    return app
