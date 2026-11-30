"""Etapa 5 — integração com os outros módulos da plataforma.

- Voz: `texto_alerta` é o que o TTS lê para o operador.
- LLM: `payload_llm` é o pedido que o módulo LLM recebe para descrever a cena e rascunhar o registro.
- Front-End: `Publicador` envia cada novo alerta por WebSocket (tempo real) e, se configurado, por webhook.
"""
from __future__ import annotations

import asyncio
import json
import logging

log = logging.getLogger("visao.integracao")

SEVERIDADE_FALADA = {"CRITICA": "crítica", "ALTA": "alta", "MEDIA": "média", "BAIXA": "baixa"}


def _km(km) -> str:
    return f"km {km:.1f}".replace(".", ",") if isinstance(km, (int, float)) else ""


def texto_alerta(evento: dict, tipos_cfg: dict) -> str:
    o = evento["origem"]
    tipo = evento["tipo_sugerido"]
    falado = tipos_cfg.get(tipo, {}).get("texto_voz", tipo.replace("_", " ").lower())
    local = ", ".join(x for x in [_km(o.get("km")), f"sentido {o['sentido'].lower()}" if o.get("sentido") else "",
                                  o.get("rodovia") or ""] if x) or f"câmera {o.get('camera_id')}"
    return (f"Atenção: {falado} em {local}. Severidade {SEVERIDADE_FALADA.get(evento['severidade'], evento['severidade'].lower())}, "
            f"confiança {100 * evento['confianca']:.0f}%. Aguardando validação do operador.")


def payload_llm(evento: dict) -> dict:
    """Pedido para o módulo LLM. O LLM só redige: a decisão final continua com o operador."""
    resumo = {k: evento[k] for k in ["event_id", "tipo_sugerido", "tipos_secundarios", "severidade", "confianca",
                                     "origem", "timestamp", "motivos", "recursos_sugeridos"]}
    resumo["objetos"] = sorted({d["classe"] for d in evento.get("deteccoes", [])})
    return {
        "tarefa": "descrever_ocorrencia_e_rascunhar_registro",
        "instrucoes": ("Você recebe um evento candidato do sistema de visão de uma concessionária de rodovias. "
                       "1) Descreva em até 2 frases o que provavelmente aconteceu, sem afirmar o que não está nas evidências. "
                       "2) Classifique no padrão de ocorrências da concessionária. 3) Sugira recursos. "
                       "4) Gere um RASCUNHO de registro marcado como 'pendente de validação do operador'."),
        "evento": resumo,
        "imagem_url": evento["evidencias"]["imagem_anotada"],
    }


class Publicador:
    """Mantém os WebSockets do Front-End (CCO) e repassa cada alerta novo."""

    def __init__(self, webhook_url: str | None = None):
        self.conexoes: set = set()
        self.webhook_url = webhook_url

    async def conectar(self, ws):
        await ws.accept()
        self.conexoes.add(ws)

    def desconectar(self, ws):
        self.conexoes.discard(ws)

    async def publicar(self, mensagem: dict):
        texto = json.dumps(mensagem, ensure_ascii=False, default=str)
        mortas = []
        for ws in list(self.conexoes):
            try:
                await ws.send_text(texto)
            except Exception:
                mortas.append(ws)
        for ws in mortas:
            self.desconectar(ws)
        if self.webhook_url:
            await asyncio.to_thread(self._webhook, texto)

    def _webhook(self, texto: str):
        import urllib.request
        try:
            req = urllib.request.Request(self.webhook_url, data=texto.encode(), headers={"Content-Type": "application/json"})
            urllib.request.urlopen(req, timeout=5).read()
        except Exception as e:  # falha de integração não pode derrubar a visão
            log.warning("webhook falhou: %s", e)
