"""Pipeline completo com modelos falsos: evento, deduplicação, Human-in-the-Loop e métricas."""
import numpy as np
import pytest

from visao_motiva.cena import NORMAL
from visao_motiva.qualidade import pre_processar
from visao_motiva.repositorio import EventoJaValidado

FOGO = {NORMAL: 0.05, "INCENDIO": 0.95}


def test_imagem_normal_nao_gera_evento(fabrica, imagem):
    r = fabrica(probs={NORMAL: 0.97}).analisar(imagem, "CAM-042")
    assert not r.notificar_operador and r.evento is None
    assert r.dict()["ocorrencia_detectada"] is False


def test_ocorrencia_gera_evento_pendente_com_contrato_da_sprint1(fabrica, imagem):
    r = fabrica(probs=FOGO).analisar(imagem, "CAM-042")
    ev = r.evento
    assert r.notificar_operador and ev["status"] == "PENDENTE_VALIDACAO"
    for campo in ["event_id", "tipo_sugerido", "severidade", "confianca", "origem", "timestamp", "deteccoes", "modelo", "validacao"]:
        assert campo in ev
    assert ev["origem"]["km"] == 123.4 and ev["origem"]["sentido"] == "SUL"     # veio do cadastro da câmera
    assert "km 123,4" in ev["texto_alerta"]


def test_deduplicacao_na_mesma_camera(fabrica, imagem):
    p = fabrica(probs=FOGO)
    r1 = p.analisar(imagem, "CAM-042", timestamp="2026-11-27T10:00:00+00:00")
    r2 = p.analisar(imagem, "CAM-042", timestamp="2026-11-27T10:01:00+00:00")
    r3 = p.analisar(imagem, "CAM-042", timestamp="2026-11-27T10:20:00+00:00")   # fora da janela de 300 s
    assert r1.notificar_operador and not r2.notificar_operador and r2.duplicado_de == r1.evento["event_id"]
    assert r3.notificar_operador and r3.evento["event_id"] != r1.evento["event_id"]
    assert p.repo.obter_evento(r1.evento["event_id"])["agrupamento"]["deteccoes_agrupadas"] == 2


def test_upload_avulso_nao_deduplica(fabrica, imagem):
    p = fabrica(probs=FOGO)
    assert p.analisar(imagem, None).notificar_operador and p.analisar(imagem, None).notificar_operador


def test_confirmar_grava_no_sistema_de_ocorrencias(fabrica, imagem):
    p = fabrica(probs=FOGO)
    ev = p.analisar(imagem, "CAM-042").evento
    v = p.repo.validar(ev["event_id"], "op-1", "CONFIRMAR")
    assert v["status"] == "CONFIRMADO" and v["gravado_no_sistema_de_ocorrencias"]
    reg = p.repo.ocorrencias_registradas()
    assert reg[0]["event_id"] == ev["event_id"] and reg[0]["auditoria"]["operador_id"] == "op-1"
    with pytest.raises(EventoJaValidado):
        p.repo.validar(ev["event_id"], "op-2", "DESCARTAR")


def test_descartar_nao_grava_e_vira_rotulo_de_falso_positivo(fabrica, imagem):
    p = fabrica(probs=FOGO)
    ev = p.analisar(imagem, "CAM-042").evento
    p.repo.validar(ev["event_id"], "op-1", "DESCARTAR", observacao="reflexo do sol")
    assert p.repo.ocorrencias_registradas() == []
    rot = p.repo.rotulos_feedback()
    assert rot[0]["falso_positivo"] and rot[0]["tipo_final"] == "SEM_OCORRENCIA"
    assert p.repo.metricas()["taxa_aceitacao_operador"] == 0.0


def test_corrigir_exige_tipo(fabrica, imagem):
    p = fabrica(probs=FOGO)
    ev = p.analisar(imagem, "CAM-042").evento
    with pytest.raises(ValueError):
        p.repo.validar(ev["event_id"], "op-1", "CORRIGIR")
    v = p.repo.validar(ev["event_id"], "op-1", "CORRIGIR", corrigido_para="POSSIVEL_ACIDENTE")
    assert v["status"] == "CORRIGIDO" and p.repo.ocorrencias_registradas()[0]["tipo"] == "POSSIVEL_ACIDENTE"


def test_evidencia_salva(fabrica, imagem):
    p = fabrica(probs=FOGO)
    ev = p.analisar(imagem, "CAM-042").evento
    assert p.caminho_evidencia(ev["event_id"]).exists()


def test_clahe_em_imagem_escura():
    escura = np.full((200, 300, 3), 20, np.uint8)
    escura[50:150, 100:200] = 45
    _, q = pre_processar(escura, {"brilho_min": 70, "contraste_min": 30})
    assert "ESCURA" in q["alertas"] and q["realce_aplicado"]
