"""Persistência (SQLite) — eventos candidatos, análises, validação humana e o "sistema de ocorrências".

Human-in-the-Loop: um evento só vira ocorrência registrada depois que o operador CONFIRMA ou CORRIGE.
Toda decisão do operador vira rótulo para retreino (MLOps), inclusive os descartes (falsos positivos).
Em produção, trocar por PostgreSQL; a interface pública desta classe não muda.
"""
from __future__ import annotations

import json
import sqlite3
import threading
from datetime import datetime, timezone
from pathlib import Path

from .dominio import agora_iso

ESQUEMA = """
CREATE TABLE IF NOT EXISTS analises (
    analise_id TEXT PRIMARY KEY, criado_em TEXT, timestamp_frame TEXT, camera_id TEXT, fonte TEXT,
    ocorrencia INTEGER, notificado INTEGER, tipo TEXT, score REAL, latencia_ms REAL, event_id TEXT, duplicado_de TEXT);
CREATE TABLE IF NOT EXISTS eventos (
    event_id TEXT PRIMARY KEY, camera_id TEXT, tipo TEXT, severidade TEXT, prioridade INTEGER, status TEXT,
    confianca REAL, criado_em TEXT, ultima_deteccao TEXT, atualizado_em TEXT, dados TEXT);
CREATE INDEX IF NOT EXISTS ix_eventos_cam_tipo ON eventos(camera_id, tipo, ultima_deteccao);
CREATE INDEX IF NOT EXISTS ix_eventos_status ON eventos(status, prioridade);
CREATE TABLE IF NOT EXISTS validacoes (
    id INTEGER PRIMARY KEY AUTOINCREMENT, event_id TEXT, operador_id TEXT, decisao TEXT, tipo_sugerido TEXT,
    tipo_final TEXT, observacao TEXT, criado_em TEXT);
CREATE TABLE IF NOT EXISTS ocorrencias_registradas (
    id INTEGER PRIMARY KEY AUTOINCREMENT, event_id TEXT UNIQUE, tipo TEXT, severidade TEXT, camera_id TEXT,
    rodovia TEXT, km REAL, sentido TEXT, registrado_em TEXT, operador_id TEXT, auditoria TEXT);
"""

DECISOES = {"CONFIRMAR": "CONFIRMADO", "CORRIGIR": "CORRIGIDO", "DESCARTAR": "DESCARTADO"}


class EventoNaoEncontrado(KeyError):
    pass


class EventoJaValidado(ValueError):
    pass


def _dt(ts: str) -> datetime:
    d = datetime.fromisoformat(ts.replace("Z", "+00:00"))
    return d if d.tzinfo else d.replace(tzinfo=timezone.utc)


class Repositorio:
    def __init__(self, caminho: str | Path):
        caminho = Path(caminho)
        if str(caminho) != ":memory:":
            caminho.parent.mkdir(parents=True, exist_ok=True)
        self.con = sqlite3.connect(str(caminho), check_same_thread=False)
        self.con.row_factory = sqlite3.Row
        self.trava = threading.Lock()
        with self.trava:
            self.con.executescript(ESQUEMA)

    # ------------------------------------------------------------------ escrita
    def salvar_analise(self, r: dict):
        with self.trava, self.con:
            self.con.execute("INSERT INTO analises VALUES (?,?,?,?,?,?,?,?,?,?,?,?)", (
                r["analise_id"], agora_iso(), r["timestamp"], r["origem"]["camera_id"], r["origem"]["fonte"],
                int(r["ocorrencia_detectada"]), int(r["notificar_operador"]), r["decisao"]["tipo_sugerido"],
                r["decisao"]["score_ocorrencia"], r["latencia_ms"].get("total"), (r.get("evento") or {}).get("event_id"),
                r.get("duplicado_de")))

    def salvar_evento(self, ev: dict):
        with self.trava, self.con:
            self.con.execute("INSERT INTO eventos VALUES (?,?,?,?,?,?,?,?,?,?,?)", (
                ev["event_id"], ev["origem"]["camera_id"], ev["tipo_sugerido"], ev["severidade"], ev["prioridade"],
                ev["status"], ev["confianca"], agora_iso(), ev["timestamp"], agora_iso(), json.dumps(ev, ensure_ascii=False)))

    def _atualizar(self, ev: dict):
        self.con.execute("UPDATE eventos SET status=?, ultima_deteccao=?, atualizado_em=?, dados=? WHERE event_id=?",
                         (ev["status"], ev["agrupamento"]["ultima_deteccao"], agora_iso(), json.dumps(ev, ensure_ascii=False),
                          ev["event_id"]))

    # ------------------------------------------------------------------ deduplicação
    def buscar_duplicado(self, camera_id: str, tipo: str, timestamp: str, janela_s: float, janela_descarte_s: float) -> dict | None:
        """Mesmo evento visto de novo pela mesma câmera → agrupa em vez de criar outro alerta."""
        with self.trava:
            linhas = self.con.execute(
                "SELECT dados, status, ultima_deteccao FROM eventos WHERE camera_id=? AND tipo=? "
                "ORDER BY ultima_deteccao DESC LIMIT 5", (camera_id, tipo)).fetchall()
        t = _dt(timestamp)
        for l in linhas:
            janela = janela_descarte_s if l["status"] == "DESCARTADO" else janela_s
            if abs((t - _dt(l["ultima_deteccao"])).total_seconds()) <= janela:
                return json.loads(l["dados"])
        return None

    def agrupar(self, event_id: str, timestamp: str) -> dict:
        with self.trava, self.con:
            ev = self._obter(event_id)
            ag = ev["agrupamento"]
            ag["deteccoes_agrupadas"] = ag.get("deteccoes_agrupadas", 1) + 1
            if _dt(timestamp) > _dt(ag["ultima_deteccao"]):
                ag["ultima_deteccao"] = timestamp
            self._atualizar(ev)
            return ev

    # ------------------------------------------------------------------ leitura
    def _obter(self, event_id: str) -> dict:
        l = self.con.execute("SELECT dados FROM eventos WHERE event_id=?", (event_id,)).fetchone()
        if not l:
            raise EventoNaoEncontrado(event_id)
        return json.loads(l["dados"])

    def obter_evento(self, event_id: str) -> dict:
        with self.trava:
            return self._obter(event_id)

    def listar_eventos(self, status: str | None = None, camera_id: str | None = None, limite: int = 50) -> list[dict]:
        sql, args = "SELECT dados FROM eventos WHERE 1=1", []
        if status:
            sql += " AND status=?"; args.append(status)
        if camera_id:
            sql += " AND camera_id=?"; args.append(camera_id)
        sql += " ORDER BY (status='PENDENTE_VALIDACAO') DESC, prioridade ASC, ultima_deteccao DESC LIMIT ?"
        args.append(int(limite))
        with self.trava:
            return [json.loads(l["dados"]) for l in self.con.execute(sql, args).fetchall()]

    # ------------------------------------------------------------------ Human-in-the-Loop
    def validar(self, event_id: str, operador_id: str, decisao: str, corrigido_para: str | None = None,
                observacao: str | None = None) -> dict:
        decisao = decisao.upper()
        if decisao not in DECISOES:
            raise ValueError(f"decisão inválida: {decisao} (use CONFIRMAR, CORRIGIR ou DESCARTAR)")
        if decisao == "CORRIGIR" and not corrigido_para:
            raise ValueError("CORRIGIR exige 'corrigido_para' (o tipo correto)")
        if decisao == "CORRIGIR" and corrigido_para == "SEM_OCORRENCIA":
            decisao = "DESCARTAR"
        with self.trava, self.con:
            ev = self._obter(event_id)
            if ev["status"] != "PENDENTE_VALIDACAO":
                raise EventoJaValidado(f"evento já validado: {ev['status']}")
            agora = agora_iso()
            tipo_final = {"CONFIRMAR": ev["tipo_sugerido"], "CORRIGIR": corrigido_para, "DESCARTAR": "SEM_OCORRENCIA"}[decisao]
            ev["status"] = DECISOES[decisao]
            ev["validacao"] = {"operador_id": operador_id, "decisao": decisao, "corrigido_para": corrigido_para,
                               "observacao": observacao, "timestamp": agora}
            ev["rotulo_treino"] = {"tipo": tipo_final, "falso_positivo": decisao == "DESCARTAR"}
            ev["gravado_no_sistema_de_ocorrencias"] = decisao != "DESCARTAR"
            self._atualizar(ev)
            self.con.execute("INSERT INTO validacoes (event_id, operador_id, decisao, tipo_sugerido, tipo_final, observacao, criado_em) "
                             "VALUES (?,?,?,?,?,?,?)", (event_id, operador_id, decisao, ev["tipo_sugerido"], tipo_final, observacao, agora))
            if decisao != "DESCARTAR":
                o = ev["origem"]
                auditoria = {"modelo": ev["modelo"], "confianca": ev["confianca"], "tipo_sugerido": ev["tipo_sugerido"],
                             "decisao": decisao, "operador_id": operador_id, "validado_em": agora}
                self.con.execute("INSERT INTO ocorrencias_registradas (event_id, tipo, severidade, camera_id, rodovia, km, sentido, "
                                 "registrado_em, operador_id, auditoria) VALUES (?,?,?,?,?,?,?,?,?,?)",
                                 (event_id, tipo_final, ev["severidade"], o["camera_id"], o.get("rodovia"), o.get("km"),
                                  o.get("sentido"), agora, operador_id, json.dumps(auditoria, ensure_ascii=False)))
            return ev

    def ocorrencias_registradas(self, limite: int = 50) -> list[dict]:
        with self.trava:
            ls = self.con.execute("SELECT * FROM ocorrencias_registradas ORDER BY id DESC LIMIT ?", (limite,)).fetchall()
        return [dict(l) | {"auditoria": json.loads(l["auditoria"])} for l in ls]

    def rotulos_feedback(self) -> list[dict]:
        """Exporta as decisões do operador como rótulos (entrada do ciclo de retreino)."""
        with self.trava:
            ls = self.con.execute("SELECT v.*, e.dados FROM validacoes v JOIN eventos e USING(event_id) ORDER BY v.id").fetchall()
        out = []
        for l in ls:
            ev = json.loads(l["dados"])
            out.append({"event_id": l["event_id"], "camera_id": ev["origem"]["camera_id"], "timestamp": ev["timestamp"],
                        "tipo_sugerido": l["tipo_sugerido"], "tipo_final": l["tipo_final"], "decisao": l["decisao"],
                        "falso_positivo": l["decisao"] == "DESCARTAR", "confianca_modelo": ev["confianca"],
                        "deteccoes": ev["deteccoes"], "imagem_original": ev.get("evidencias", {}).get("arquivo_original"),
                        "modelo": ev["modelo"]})
        return out

    def metricas(self) -> dict:
        """Métricas de negócio da arquitetura: taxa de aceitação, falsos positivos por câmera, latência."""
        with self.trava:
            a = self.con.execute("SELECT COUNT(*) n, SUM(ocorrencia) oc, SUM(notificado) nt, SUM(duplicado_de IS NOT NULL) dup, "
                                 "AVG(latencia_ms) lat FROM analises").fetchone()
            st = dict(self.con.execute("SELECT status, COUNT(*) FROM eventos GROUP BY status").fetchall())
            fp = self.con.execute("SELECT e.camera_id, COUNT(*) n, SUM(v.decisao='DESCARTAR') fp FROM validacoes v "
                                  "JOIN eventos e USING(event_id) GROUP BY e.camera_id").fetchall()
            tipos = dict(self.con.execute("SELECT tipo, COUNT(*) FROM eventos GROUP BY tipo").fetchall())
        validados = sum(v for k, v in st.items() if k != "PENDENTE_VALIDACAO")
        aceitos = st.get("CONFIRMADO", 0) + st.get("CORRIGIDO", 0)
        return {
            "analises": a["n"], "com_ocorrencia": a["oc"] or 0, "notificacoes_enviadas": a["nt"] or 0,
            "agrupadas_por_deduplicacao": a["dup"] or 0,
            "latencia_media_ms": round(a["lat"], 1) if a["lat"] else None,
            "eventos_por_status": st, "eventos_por_tipo": tipos,
            "taxa_aceitacao_operador": round(aceitos / validados, 3) if validados else None,
            "falsos_positivos_por_camera": {l["camera_id"]: {"validados": l["n"], "descartados": l["fp"]} for l in fp},
        }
