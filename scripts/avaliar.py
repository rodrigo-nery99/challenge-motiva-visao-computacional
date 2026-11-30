"""Avalia a rotina "notificar ou não" no conjunto de validação (dados/manifesto_validacao.csv).

Etapas:
1. Roda os modelos UMA vez por imagem e guarda detecções + probabilidades de cena em cache (JSON).
2. Reaplica o motor de regras sobre o cache. Assim dá para calibrar limiares e comparar variantes sem reinferir.
3. Gera métricas (precisão, recall, especificidade, F1), por fonte e por tipo, matriz de confusão e latência.

Uso:
    python scripts/avaliar.py --conjunto calibracao --calibrar     # escolhe o limiar global (só na calibração!)
    python scripts/avaliar.py --conjunto teste                     # métricas finais + comparação de variantes
    python scripts/avaliar.py --conjunto teste --robustez          # + noite / neblina / desfoque sintéticos
"""
from __future__ import annotations

import argparse
import copy
import csv
import json
import statistics
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ))

from visao_motiva.captura import ler_imagem  # noqa: E402
from visao_motiva.config import carregar_config  # noqa: E402
from visao_motiva.dominio import Deteccao  # noqa: E402
from visao_motiva.pipeline import PipelineVisao  # noqa: E402
from visao_motiva.regras import MotorRegras  # noqa: E402

# Cores (paleta de referência do guia de visualização): azul = série 1, laranja = série 2, aqua = série 3
AZUL, LARANJA, AQUA, TEXTO, TEXTO2 = "#257de0", "#f47230", "#00b894", "#191919", "#666666"


# ------------------------------------------------------------------------------------------- inferência + cache
def inferir(pipe: PipelineVisao, linhas: list[dict], cache_arq: Path, degradar=None, rotulo_cache="") -> dict:
    cache = json.loads(cache_arq.read_text()) if cache_arq.exists() else {}
    novos = 0
    t0 = time.time()
    for i, l in enumerate(linhas):
        chave = l["arquivo"] + rotulo_cache
        if chave in cache:
            continue
        caminho = Path(l["arquivo"])
        img = ler_imagem(caminho if caminho.is_absolute() else RAIZ / caminho)
        if degradar:
            img = degradar(img)
        r = pipe.analisar(img, persistir=False, gerar_evidencia=False, origem=Path(l["arquivo"]).name)
        cache[chave] = {"deteccoes": [d.dict() for d in r.deteccoes], "cena": r.cena, "qualidade": r.qualidade,
                        "latencia_ms": r.latencia_ms}
        novos += 1
        if novos % 50 == 0:
            print(f"  {i + 1}/{len(linhas)} imagens ({(time.time() - t0) / novos * 1000:.0f} ms/img)", flush=True)
            cache_arq.write_text(json.dumps(cache))
    if novos:
        cache_arq.write_text(json.dumps(cache))
    return cache


VEICULOS_S1 = {"car", "truck", "bus", "motorcycle", "bicycle", "crashed car", "overturned vehicle", "damaged truck",
               "ambulance", "fire truck", "police car", "tow truck"}
ANIMAIS_S1 = {"cow", "horse", "dog", "sheep", "bird", "cat", "elephant", "bear", "zebra", "giraffe"}
REGRAS_SPRINT1 = [  # cópia fiel de classificar_evento() da PoC (03_POC, célula 11)
    ("INCENDIO", lambda c: bool(c & {"fire", "smoke"})),
    ("POSSIVEL_ACIDENTE", lambda c: bool(c & {"crashed car", "overturned vehicle", "damaged truck"})),
    ("ANIMAL_NA_PISTA", lambda c: bool(c & ANIMAIS_S1)),
    ("OBSTACULO_NA_PISTA", lambda c: "debris on road" in c),
    ("OCORRENCIA_EM_ATENDIMENTO", lambda c: bool(c & {"ambulance", "fire truck", "police car", "tow truck"})),
    ("PEDESTRE_NA_VIA", lambda c: "person" in c and bool(c & VEICULOS_S1)),
    ("DANO_PAVIMENTO", lambda c: "pothole" in c),
    ("OBRA_SINALIZACAO", lambda c: bool(c & {"traffic cone", "road barrier"})),
]


class _DecisaoS1:
    def __init__(self, tipos):
        self.notificar_operador = bool(tipos)
        self.tipo_sugerido = tipos[0] if tipos else "SEM_OCORRENCIA"
        self.tipos_secundarios = tipos[1:]
        self.score_ocorrencia = float(bool(tipos))
        self.motivos = ["regra da PoC da Sprint 1"]


def decidir(motor: MotorRegras, cfg, item: dict, variante: str):
    dets = [Deteccao(**{k: v for k, v in d.items() if k in ("classe", "confianca", "bbox_xyxy", "modelo", "track_id")})
            for d in item["deteccoes"]]
    if variante == "sprint1":
        classes = {d.classe for d in dets}
        return _DecisaoS1([t for t, regra in REGRAS_SPRINT1 if regra(classes)])
    cena = item["cena"]
    if variante == "so_detector":
        cena = None
    elif variante == "so_cena":
        dets = []
    q = item["qualidade"]
    return motor.avaliar(dets, cena, cfg.camera(None), q["largura"], q["altura"])


def motor_variante(cfg, variante: str, limiar: float | None = None) -> MotorRegras:
    c = copy.deepcopy(cfg)
    if limiar is not None:
        c.ocorrencias["decisao"]["limiar_global"] = limiar
    if variante == "so_cena":  # CLIP puro: sem confirmação por detector
        for t in c.tipos.values():
            t.pop("requer_deteccao", None)
    return MotorRegras(c)


# ------------------------------------------------------------------------------------------- métricas
def metricas(y: list[int], p: list[int]) -> dict:
    tp = sum(a and b for a, b in zip(y, p)); fp = sum((not a) and b for a, b in zip(y, p))
    fn = sum(a and (not b) for a, b in zip(y, p)); tn = len(y) - tp - fp - fn
    rec = tp / (tp + fn) if tp + fn else float("nan")
    prec = tp / (tp + fp) if tp + fp else float("nan")
    esp = tn / (tn + fp) if tn + fp else float("nan")
    f1 = 2 * prec * rec / (prec + rec) if tp else 0.0
    bal = (rec + esp) / 2 if tn + fp and tp + fn else float("nan")
    return {"n": len(y), "positivos": tp + fn, "negativos": tn + fp, "tp": tp, "fp": fp, "fn": fn, "tn": tn,
            "acuracia": (tp + tn) / len(y), "precisao": prec, "recall": rec, "especificidade": esp, "f1": f1,
            "acuracia_balanceada": bal}


def avaliar_variante(cfg, linhas, cache, variante="fusao", limiar=None, sufixo=""):
    motor = motor_variante(cfg, variante, limiar)
    preds = []
    for l in linhas:
        d = decidir(motor, cfg, cache[l["arquivo"] + sufixo], variante)
        preds.append({**l, "pred": int(d.notificar_operador), "tipo_sugerido": d.tipo_sugerido,
                      "score": round(d.score_ocorrencia, 4), "secundarios": "|".join(d.tipos_secundarios),
                      "motivo": d.motivos[0] if d.motivos else ""})
    return preds


def fmt(x):
    return "—" if x != x else f"{x:.3f}"


def tabela_md(cab, linhas):
    out = ["| " + " | ".join(cab) + " |", "|" + "|".join(["---"] * len(cab)) + "|"]
    out += ["| " + " | ".join(str(c) for c in l) + " |" for l in linhas]
    return "\n".join(out)


# ------------------------------------------------------------------------------------------- degradações sintéticas
def noite(img):
    x = (img.astype(np.float32) / 255) ** 2.2 * 0.45 * 255
    x += np.random.default_rng(0).normal(0, 6, x.shape)
    return np.clip(x, 0, 255).astype(np.uint8)


def neblina(img):
    return cv2.addWeighted(img, 0.45, np.full_like(img, 215), 0.55, 0)


def desfoque(img):
    k = max(5, (img.shape[1] // 90) | 1)
    return cv2.GaussianBlur(img, (k, k), 0)


DEGRADACOES = {"noite": noite, "neblina": neblina, "desfoque": desfoque}


# ------------------------------------------------------------------------------------------- gráficos
def graficos(saida: Path, preds: list[dict], comparacao: dict, cfg):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 10, "axes.edgecolor": "#c8c8c8", "axes.labelcolor": TEXTO, "xtick.color": TEXTO2,
                         "ytick.color": TEXTO2, "text.color": TEXTO})

    # 1) comparação de variantes (recall e especificidade) — barras agrupadas, 2 séries
    nomes = list(comparacao)
    rec = [comparacao[n]["recall"] for n in nomes]
    esp = [comparacao[n]["especificidade"] for n in nomes]
    fig, ax = plt.subplots(figsize=(7.5, 3.6))
    x = np.arange(len(nomes)); w = 0.36
    b1 = ax.bar(x - w / 2 - 0.01, rec, w, color=AZUL, label="Recall (ocorrências notificadas)")
    b2 = ax.bar(x + w / 2 + 0.01, esp, w, color=LARANJA, label="Especificidade (cenas normais sem alerta)")
    for bars in (b1, b2):
        for b in bars:
            ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.015, f"{b.get_height():.0%}", ha="center", fontsize=9, color=TEXTO)
    ax.set_xticks(x, nomes); ax.set_ylim(0, 1.12); ax.set_yticks([0, .25, .5, .75, 1], ["0%", "25%", "50%", "75%", "100%"])
    ax.spines[["top", "right"]].set_visible(False); ax.grid(axis="y", color="#ececec"); ax.set_axisbelow(True)
    ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=2)
    ax.set_title("Conjunto de teste: decisão de notificar o operador", loc="left", fontsize=11)
    fig.tight_layout(); fig.savefig(saida / "comparacao_variantes.png", dpi=140); plt.close(fig)

    # 2) matriz rótulo × tipo sugerido (sequencial, um tom)
    rotulos = sorted({p["rotulo"] for p in preds}, key=lambda t: (t == "SEM_OCORRENCIA", t))
    tipos = rotulos + sorted({p["tipo_sugerido"] for p in preds} - set(rotulos))
    m = np.zeros((len(rotulos), len(tipos)), int)
    for p in preds:
        m[rotulos.index(p["rotulo"]), tipos.index(p["tipo_sugerido"])] += 1
    frac = m / m.sum(1, keepdims=True)
    fig, ax = plt.subplots(figsize=(1.0 * len(tipos) + 2.5, 0.55 * len(rotulos) + 1.8))
    ax.imshow(frac, cmap="Blues", vmin=0, vmax=1, aspect="auto")
    for i in range(len(rotulos)):
        for j in range(len(tipos)):
            if m[i, j]:
                ax.text(j, i, m[i, j], ha="center", va="center", fontsize=9, color="white" if frac[i, j] > 0.55 else TEXTO)
    nomes = {"ANIMAL_NA_PISTA": "animal", "DANO_PAVIMENTO": "dano no pavimento", "INCENDIO": "incêndio",
             "OBRA_SINALIZACAO": "obra/sinalização", "POSSIVEL_ACIDENTE": "acidente", "SEM_OCORRENCIA": "sem ocorrência",
             "OBSTACULO_NA_PISTA": "obstáculo", "OCORRENCIA_EM_ATENDIMENTO": "em atendimento", "PEDESTRE_NA_VIA": "pedestre"}
    curto = lambda t: nomes.get(t, t.lower())
    ax.set_xticks(range(len(tipos)), [curto(t) for t in tipos], rotation=35, ha="right")
    ax.set_yticks(range(len(rotulos)), [curto(t) for t in rotulos])
    ax.set_xlabel("tipo sugerido pelo protótipo"); ax.set_ylabel("rótulo verdadeiro")
    ax.set_title("Tipo sugerido × rótulo (teste) — números = imagens", loc="left", fontsize=11)
    fig.tight_layout(); fig.savefig(saida / "matriz_tipos.png", dpi=140); plt.close(fig)


# ------------------------------------------------------------------------------------------- principal
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifesto", type=Path, default=RAIZ / "dados" / "manifesto_validacao.csv")
    ap.add_argument("--conjunto", choices=["calibracao", "teste"], default="teste")
    ap.add_argument("--config", type=Path, default=None)
    ap.add_argument("--saida", type=Path, default=RAIZ / "resultados")
    ap.add_argument("--calibrar", action="store_true", help="varre o limiar global e sugere o valor")
    ap.add_argument("--robustez", action="store_true", help="avalia noite/neblina/desfoque sintéticos")
    ap.add_argument("--open-vocab", action="store_true", help="liga o detector open-vocabulary (YOLOE) nesta avaliação")
    args = ap.parse_args()

    cfg = carregar_config(args.config)
    if args.open_vocab:
        cfg.geral["detector_open_vocab"]["habilitado"] = True
    linhas = [l for l in csv.DictReader(open(args.manifesto, encoding="utf-8")) if l["conjunto"] == args.conjunto]
    for l in linhas:
        l["y"] = int(l["notificar_esperado"])
    saida = args.saida / args.conjunto
    saida.mkdir(parents=True, exist_ok=True)
    sufixo_ov = "_openvocab" if args.open_vocab else ""
    print(f"{len(linhas)} imagens ({args.conjunto}); carregando modelos...")
    pipe = PipelineVisao.construir(cfg, com_repositorio=False, anonimizador=None)
    cache = inferir(pipe, linhas, saida / f"cache_inferencia{sufixo_ov}.json")
    relatorio = {"conjunto": args.conjunto, "n": len(linhas), "limiar_global": cfg.decisao["limiar_global"],
                 "modelos": pipe.modelos()}

    # --- calibração do limiar global
    if args.calibrar:
        varredura = []
        for lim in np.round(np.arange(0.30, 0.91, 0.05), 2):
            pr = avaliar_variante(cfg, linhas, cache, "fusao", float(lim))
            m = metricas([p["y"] for p in pr], [p["pred"] for p in pr])
            varredura.append({"limiar": float(lim), **m})
        # critério: maior acurácia balanceada com recall >= 0,90 (perder ocorrência custa mais que um falso alarme)
        ok = [v for v in varredura if v["recall"] >= 0.90] or varredura
        melhor = max(ok, key=lambda v: (v["acuracia_balanceada"], v["limiar"]))
        relatorio["calibracao"] = {"criterio": "max acurácia balanceada com recall >= 0,90", "sugerido": melhor["limiar"],
                                   "varredura": varredura}
        print(tabela_md(["limiar", "recall", "especif.", "precisão", "F1", "acur. bal."],
                        [[v["limiar"], fmt(v["recall"]), fmt(v["especificidade"]), fmt(v["precisao"]), fmt(v["f1"]),
                          fmt(v["acuracia_balanceada"])] for v in varredura]))
        print(f"→ limiar sugerido: {melhor['limiar']}  (config atual: {cfg.decisao['limiar_global']})")

    # --- variantes (ablação) com o limiar da config
    variantes = {"PoC Sprint 1\n(YOLO11 + regras)": "sprint1", "Só detector\n(regras novas)": "so_detector",
                 "Só cena\n(CLIP)": "so_cena", "Fusão\n(protótipo)": "fusao"}
    comparacao = {}
    for nome, v in variantes.items():
        pr = avaliar_variante(cfg, linhas, cache, v)
        comparacao[nome] = metricas([p["y"] for p in pr], [p["pred"] for p in pr])
    relatorio["variantes"] = {k.replace("\n", " "): v for k, v in comparacao.items()}

    preds = avaliar_variante(cfg, linhas, cache, "fusao")
    relatorio["geral"] = metricas([p["y"] for p in preds], [p["pred"] for p in preds])
    por_fonte = defaultdict(list)
    for p in preds:
        por_fonte[p["fonte"]].append(p)
    relatorio["por_fonte"] = {f: metricas([p["y"] for p in ps], [p["pred"] for p in ps]) for f, ps in por_fonte.items()}
    por_rotulo = defaultdict(list)
    for p in preds:
        por_rotulo[p["rotulo"]].append(p)
    relatorio["por_rotulo"] = {
        r: {"n": len(ps), "notificadas": sum(p["pred"] for p in ps),
            "tipo_correto": sum(p["tipo_sugerido"] == r for p in ps),
            "tipo_correto_ou_secundario": sum(p["tipo_sugerido"] == r or r in p["secundarios"].split("|") for p in ps)}
        for r, ps in sorted(por_rotulo.items())}
    lat = [cache[l["arquivo"]]["latencia_ms"]["total"] for l in linhas]
    relatorio["latencia_ms"] = {"mediana": statistics.median(lat), "p95": float(np.percentile(lat, 95)), "media": statistics.mean(lat)}

    with open(saida / f"predicoes{sufixo_ov}.csv", "w", newline="", encoding="utf-8") as f:
        campos = ["arquivo", "fonte", "rotulo", "detalhe", "y", "pred", "tipo_sugerido", "secundarios", "score", "motivo"]
        w = csv.DictWriter(f, fieldnames=campos, extrasaction="ignore")
        w.writeheader()
        for p in preds:
            w.writerow({**p, "arquivo": Path(p["arquivo"]).name})

    # --- robustez
    if args.robustez:
        rng = np.random.default_rng(42)
        amostra = [linhas[i] for i in sorted(rng.choice(len(linhas), size=min(120, len(linhas)), replace=False))]
        relatorio["robustez"] = {"n": len(amostra), "original": metricas([l["y"] for l in amostra],
                                 [p["pred"] for p in avaliar_variante(cfg, amostra, cache, "fusao")])}
        for nome, fn in DEGRADACOES.items():
            print(f"robustez: {nome}")
            cache_d = inferir(pipe, amostra, saida / f"cache_robustez{sufixo_ov}.json", degradar=fn, rotulo_cache=f"#{nome}")
            pr = avaliar_variante(cfg, amostra, cache_d, "fusao", sufixo=f"#{nome}")
            m = metricas([p["y"] for p in pr], [p["pred"] for p in pr])
            m["realce_clahe_aplicado"] = sum(cache_d[l["arquivo"] + f"#{nome}"]["qualidade"]["realce_aplicado"] for l in amostra)
            relatorio["robustez"][nome] = m

    if not args.open_vocab:
        graficos(saida, preds, comparacao, cfg)
    (saida / f"metricas{sufixo_ov}.json").write_text(json.dumps(relatorio, indent=2, ensure_ascii=False, default=float))

    g = relatorio["geral"]
    print(f"\n== {args.conjunto} ({len(linhas)} imagens, limiar {cfg.decisao['limiar_global']}) ==")
    print(f"recall {fmt(g['recall'])} · especificidade {fmt(g['especificidade'])} · precisão {fmt(g['precisao'])} · "
          f"F1 {fmt(g['f1'])} · acurácia {fmt(g['acuracia'])} (tp {g['tp']} fp {g['fp']} fn {g['fn']} tn {g['tn']})")
    print(tabela_md(["variante", "recall", "especificidade", "precisão", "F1"],
                    [[k.replace("\n", " "), fmt(v["recall"]), fmt(v["especificidade"]), fmt(v["precisao"]), fmt(v["f1"])]
                     for k, v in comparacao.items()]))
    print(tabela_md(["fonte", "n", "recall", "especificidade", "precisão"],
                    [[f, m["n"], fmt(m["recall"]), fmt(m["especificidade"]), fmt(m["precisao"])] for f, m in relatorio["por_fonte"].items()]))
    print(tabela_md(["rótulo", "n", "notificadas", "tipo correto", "tipo correto ou secundário"],
                    [[r, v["n"], v["notificadas"], v["tipo_correto"], v["tipo_correto_ou_secundario"]] for r, v in relatorio["por_rotulo"].items()]))
    print(f"latência (CPU): mediana {relatorio['latencia_ms']['mediana']:.0f} ms · p95 {relatorio['latencia_ms']['p95']:.0f} ms")
    if args.robustez:
        print(tabela_md(["condição", "recall", "especificidade", "CLAHE aplicado"],
                        [[k, fmt(v["recall"]), fmt(v["especificidade"]), v.get("realce_clahe_aplicado", "—")]
                         for k, v in relatorio["robustez"].items() if k != "n"]))


if __name__ == "__main__":
    main()
