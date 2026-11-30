"""Regras de decisão: cada teste é um caso que o operador entenderia."""
from conftest import det

from visao_motiva.cena import NORMAL
from visao_motiva.config import Camera
from visao_motiva.regras import MotorRegras

SEM_ROI = Camera("UPLOAD", cadastrada=False)
COM_ROI = Camera("CAM-X", roi_pista=[[0, 0.5], [1, 0.5], [1, 1], [0, 1]])   # metade de baixo = pista
W, H = 640, 480


def decidir(cfg, dets, probs, camera=SEM_ROI):
    return MotorRegras(cfg).avaliar(dets, {"probabilidades": probs}, camera, W, H)


def test_cena_normal_nao_notifica(cfg):
    d = decidir(cfg, [det("car", 0.9, [10, 300, 200, 400])], {NORMAL: 0.92, "POSSIVEL_ACIDENTE": 0.05})
    assert not d.notificar_operador and d.tipo_sugerido == NORMAL


def test_acidente_pela_cena(cfg):
    d = decidir(cfg, [], {NORMAL: 0.2, "POSSIVEL_ACIDENTE": 0.75})
    assert d.notificar_operador and d.tipo_sugerido == "POSSIVEL_ACIDENTE" and d.severidade == "ALTA"


def test_incendio_tem_limiar_proprio_mais_sensivel(cfg):
    # 0,35 está abaixo do limiar global (0,55), mas acima do limiar do INCENDIO (0,30): crítico notifica
    d = decidir(cfg, [], {NORMAL: 0.65, "INCENDIO": 0.35})
    assert d.notificar_operador and d.tipo_sugerido == "INCENDIO" and d.prioridade == 1
    assert d.limiar_aplicado == 0.30


def test_tipo_mais_severo_vence_entre_os_que_passaram(cfg):
    d = decidir(cfg, [], {NORMAL: 0.05, "OBRA_SINALIZACAO": 0.55, "INCENDIO": 0.40})
    assert d.tipo_sugerido == "INCENDIO" and "OBRA_SINALIZACAO" in d.tipos_secundarios


def test_animal_confirmado_pelo_detector(cfg):
    d = decidir(cfg, [det("cow", 0.9, [100, 200, 300, 400])], {NORMAL: 0.6, "ANIMAL_NA_PISTA": 0.3})
    assert d.notificar_operador and d.tipo_sugerido == "ANIMAL_NA_PISTA"


def test_animal_so_na_cena_nao_vira_tipo(cfg):
    # requer_deteccao: sem 'cow/horse/...' detectado, o tipo ANIMAL não é sugerido
    d = decidir(cfg, [], {NORMAL: 0.2, "ANIMAL_NA_PISTA": 0.8})
    assert d.tipo_sugerido != "ANIMAL_NA_PISTA"
    assert abs(d.score_ocorrencia - 0.4) < 1e-6          # só 50% da massa conta como anomalia genérica
    assert not d.notificar_operador


def test_cachorro_dentro_do_carro_em_chamas_e_suprimido(cfg):
    # falso positivo visto na Sprint 1: "dog" inventado dentro do carro pegando fogo
    dets = [det("car", 0.8, [100, 100, 500, 400]), det("dog", 0.6, [200, 150, 300, 250])]
    d = decidir(cfg, dets, {NORMAL: 0.95})
    assert not d.notificar_operador
    assert "dentro da caixa" in (dets[1].ignorada or "")


def test_pessoa_sem_roi_nao_e_pedestre_na_via(cfg):
    d = decidir(cfg, [det("person", 0.95, [300, 300, 340, 420])], {NORMAL: 0.9})
    assert not d.notificar_operador


def test_pessoa_dentro_da_roi_e_pedestre_na_via(cfg):
    pessoa = det("person", 0.9, [300, 300, 340, 420])     # pés em y=420 → dentro da metade de baixo
    d = decidir(cfg, [pessoa], {NORMAL: 0.9}, COM_ROI)
    assert d.notificar_operador and d.tipo_sugerido == "PEDESTRE_NA_VIA"
    assert pessoa.na_roi and pessoa.usada_em == "PEDESTRE_NA_VIA"


def test_pessoa_fora_da_roi_e_ignorada(cfg):
    pessoa = det("person", 0.9, [300, 50, 340, 200])      # pés em y=200 → calçada / fora da pista
    d = decidir(cfg, [pessoa], {NORMAL: 0.9}, COM_ROI)
    assert not d.notificar_operador and pessoa.ignorada == "fora da ROI da pista"


def test_sem_classificador_de_cena_funciona_so_com_detector(cfg):
    d = MotorRegras(cfg).avaliar([det("horse", 0.8, [10, 10, 100, 100])], None, SEM_ROI, W, H)
    assert d.notificar_operador and d.tipo_sugerido == "ANIMAL_NA_PISTA"


def test_motivos_explicam_a_decisao(cfg):
    d = decidir(cfg, [], {NORMAL: 0.1, "INCENDIO": 0.9})
    texto = " ".join(d.motivos)
    assert "INCENDIO" in texto and "NOTIFICAR" in texto
