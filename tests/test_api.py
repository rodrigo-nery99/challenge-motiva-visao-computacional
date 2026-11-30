"""API REST + WebSocket com pipeline falso: o fluxo que o Front-End do CCO vai usar."""
import cv2
import pytest
from fastapi.testclient import TestClient

from visao_motiva.api import criar_app
from visao_motiva.cena import NORMAL


def _jpg(imagem):
    return cv2.imencode(".jpg", imagem)[1].tobytes()


@pytest.fixture
def cliente(fabrica):
    def _c(probs):
        return TestClient(criar_app(pipeline=fabrica(probs=probs)))
    return _c


def test_fluxo_completo_human_in_the_loop(cliente, imagem):
    with cliente({NORMAL: 0.1, "POSSIVEL_ACIDENTE": 0.9}) as c:
        assert c.get("/health").json()["status"] == "ok"
        with c.websocket_connect("/v1/alertas") as ws:
            r = c.post("/v1/analises", files={"imagem": ("a.jpg", _jpg(imagem), "image/jpeg")}, data={"camera_id": "CAM-042"})
            assert r.status_code == 200
            corpo = r.json()
            assert corpo["ocorrencia_detectada"] and corpo["notificar_operador"]
            assert corpo["decisao"]["tipo_sugerido"] == "POSSIVEL_ACIDENTE"
            msg = ws.receive_json()
            assert msg["tipo_mensagem"] == "NOVO_ALERTA" and msg["texto_alerta"].startswith("Atenção")
        eid = corpo["evento"]["event_id"]

        fila = c.get("/v1/eventos").json()
        assert [e["event_id"] for e in fila] == [eid]
        img = c.get(f"/v1/eventos/{eid}/evidencia")
        assert img.status_code == 200 and img.headers["content-type"] == "image/jpeg"
        assert c.get(f"/v1/eventos/{eid}/llm").json()["tarefa"] == "descrever_ocorrencia_e_rascunhar_registro"

        v = c.post(f"/v1/eventos/{eid}/validacao", json={"operador_id": "op-7", "decisao": "CONFIRMAR"})
        assert v.status_code == 200 and v.json()["status"] == "CONFIRMADO"
        assert c.post(f"/v1/eventos/{eid}/validacao", json={"operador_id": "op-7", "decisao": "DESCARTAR"}).status_code == 409
        assert c.get("/v1/eventos").json() == []                         # saiu da fila de pendentes
        assert c.get("/v1/ocorrencias").json()[0]["event_id"] == eid
        m = c.get("/v1/metricas").json()
        assert m["analises"] == 1 and m["taxa_aceitacao_operador"] == 1.0
        assert c.get("/v1/feedback/rotulos").json()[0]["tipo_final"] == "POSSIVEL_ACIDENTE"


def test_imagem_normal_responde_nao_notificar(cliente, imagem):
    with cliente({NORMAL: 0.99}) as c:
        r = c.post("/v1/analises", files={"imagem": ("n.jpg", _jpg(imagem), "image/jpeg")}).json()
        assert r["notificar_operador"] is False and r["evento"] is None and "Não notificar" in r["resumo"]


def test_base64(cliente, imagem):
    import base64
    with cliente({NORMAL: 0.1, "INCENDIO": 0.9}) as c:
        r = c.post("/v1/analises/base64", json={"imagem_base64": base64.b64encode(_jpg(imagem)).decode(), "camera_id": "CAM-117"})
        assert r.status_code == 200 and r.json()["evento"]["origem"]["km"] == 87.0


def test_erros(cliente):
    with cliente({NORMAL: 1.0}) as c:
        assert c.post("/v1/analises", files={"imagem": ("x.jpg", b"isto nao e imagem", "image/jpeg")}).status_code == 422
        assert c.get("/v1/eventos/nao-existe").status_code == 404
        assert c.post("/v1/eventos/nao-existe/validacao", json={"operador_id": "o", "decisao": "CONFIRMAR"}).status_code == 404
        assert c.post("/v1/analises/base64", json={"imagem_base64": "@@@"}).status_code == 422
