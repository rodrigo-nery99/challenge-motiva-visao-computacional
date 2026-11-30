"""Baixa os conjuntos públicos usados para calibrar e avaliar o protótipo e gera o manifesto.

Fontes (todas no GitHub, baixadas com `git clone --sparse`, só os arquivos necessários):

| Fonte | Repositório | O que usamos | Rótulo |
|---|---|---|---|
| CCTV Accident (dataset #12 da Sprint 1) | krishrustagi/Accident-Detection-System | data/val (calibração), data/test (teste) | Accident → POSSIVEL_ACIDENTE · Non Accident → SEM_OCORRENCIA |
| RAD - Road Anomaly Dataset | sarfarazmemon/Road-Anomaly-Dataset | RAD/valid (calibração), RAD/test (teste) | Accident, Potholes, Vehicles_Fire |
| RS-386 / DNIT (rodovias brasileiras) | biankatpas/Cracks-and-Potholes-in-Road-Images-Dataset | 82 amostras de dados/selecao_rs386.json (teste) | buraco → DANO_PAVIMENTO · só trinca/limpo → SEM_OCORRENCIA |
| Sprint 1 | dados/sprint1 (já no projeto) | 8 imagens + 10 frames do vídeo (teste) | rótulos da Sprint 1 |

Uso:
    python scripts/baixar_dados_validacao.py                # baixa em dados/externos e gera dados/manifesto_validacao.csv
    python scripts/baixar_dados_validacao.py --destino /tmp/dados
"""
from __future__ import annotations

import argparse
import csv
import json
import subprocess
from pathlib import Path

import cv2

RAIZ = Path(__file__).resolve().parents[1]

REPOS = {
    "cctv": ("https://github.com/krishrustagi/Accident-Detection-System.git", ["data/val/*", "data/test/*"]),
    "rad": ("https://github.com/sarfarazmemon/Road-Anomaly-Dataset.git", ["RAD/valid/*", "RAD/test/*"]),
    "rs386": ("https://github.com/biankatpas/Cracks-and-Potholes-in-Road-Images-Dataset.git", None),  # lista explícita
}
RAD_CLASSES = {"0": "POSSIVEL_ACIDENTE", "2": "DANO_PAVIMENTO", "4": "INCENDIO"}  # 1=Fighting e 3=Snatching ficam fora (não são ocorrências de rodovia)
RAD_PRIORIDADE = ["INCENDIO", "POSSIVEL_ACIDENTE", "DANO_PAVIMENTO"]
SPRINT1 = {
    "acidente_caminhao_rodovia.jpg": "POSSIVEL_ACIDENTE",
    "acidente_atendimento_bombeiros.jpg": "POSSIVEL_ACIDENTE",
    "acidente_colisao_carros.jpg": "POSSIVEL_ACIDENTE",
    "incendio_veiculo.jpg": "INCENDIO",
    "animal_na_pista.jpg": "ANIMAL_NA_PISTA",
    "buraco_pavimento.jpg": "DANO_PAVIMENTO",
    "tunel_cones_sinalizacao.jpg": "OBRA_SINALIZACAO",
    "rodovia_trafego_normal.jpg": "SEM_OCORRENCIA",
}


def git_sparse(url: str, destino: Path, padroes: list[str]) -> str:
    """Clona só os arquivos que casam com os padrões. Devolve o commit usado (reprodutibilidade)."""
    if not (destino / ".git").exists():
        subprocess.run(["git", "clone", "-q", "--depth", "1", "--filter=blob:none", "--no-checkout", url, str(destino)], check=True)
    subprocess.run(["git", "-C", str(destino), "sparse-checkout", "init", "--no-cone"], check=True)
    subprocess.run(["git", "-C", str(destino), "sparse-checkout", "set", "--no-cone", "--stdin"],
                   input="\n".join(padroes), text=True, check=True)
    subprocess.run(["git", "-C", str(destino), "checkout", "-q", "HEAD"], check=True)
    return subprocess.run(["git", "-C", str(destino), "rev-parse", "--short", "HEAD"],
                          capture_output=True, text=True, check=True).stdout.strip()


def extrair_frames_video(video: Path, pasta: Path, n: int = 10) -> list[Path]:
    """Frames do vídeo da Sprint 1 (cruzamento, tráfego normal) usados como exemplos negativos."""
    pasta.mkdir(parents=True, exist_ok=True)
    cap = cv2.VideoCapture(str(video))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 1
    saidas = []
    for i in range(n):
        idx = int((i + 0.5) * total / n)
        cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        ok, img = cap.read()
        if ok:
            p = pasta / f"video_cruzamento_frame{idx:05d}.jpg"
            cv2.imwrite(str(p), img)
            saidas.append(p)
    cap.release()
    return saidas


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--destino", type=Path, default=RAIZ / "dados" / "externos")
    ap.add_argument("--manifesto", type=Path, default=RAIZ / "dados" / "manifesto_validacao.csv")
    args = ap.parse_args()
    dest = args.destino.resolve()
    dest.mkdir(parents=True, exist_ok=True)
    linhas = []

    def add(caminho: Path, conjunto, fonte, rotulo, detalhe="", licenca=""):
        caminho = caminho.resolve()
        arquivo = str(caminho.relative_to(RAIZ)) if caminho.is_relative_to(RAIZ) else str(caminho)  # portável
        linhas.append({"arquivo": arquivo, "conjunto": conjunto, "fonte": fonte, "rotulo": rotulo,
                       "notificar_esperado": int(rotulo != "SEM_OCORRENCIA"), "detalhe": detalhe, "licenca": licenca})

    # 1) CCTV Accident Detection (Kaggle ckay16, espelhado no GitHub)
    url, padroes = REPOS["cctv"]
    commit = git_sparse(url, dest / "cctv", padroes)
    for split, conjunto in [("val", "calibracao"), ("test", "teste")]:
        for pasta, rotulo in [("Accident", "POSSIVEL_ACIDENTE"), ("Non Accident", "SEM_OCORRENCIA")]:
            for img in sorted((dest / "cctv" / "data" / split / pasta).glob("*.jpg")):
                add(img, conjunto, "CCTV_Accident", rotulo, f"{split}/{pasta}", f"Kaggle ckay16 (commit {commit})")

    # 2) RAD - Road Anomaly Dataset (rótulos YOLO)
    url, padroes = REPOS["rad"]
    commit = git_sparse(url, dest / "rad", padroes)
    for split, conjunto in [("valid", "calibracao"), ("test", "teste")]:
        for txt in sorted((dest / "rad" / "RAD" / split).glob("*.txt")):
            img = txt.with_suffix(".jpg")
            classes = {l.split()[0] for l in txt.read_text().splitlines() if l.strip()}
            tipos = [RAD_CLASSES[c] for c in classes if c in RAD_CLASSES]
            if not img.exists() or not tipos:
                continue
            rotulo = next(t for t in RAD_PRIORIDADE if t in tipos)
            add(img, conjunto, "RAD", rotulo, f"{split}", f"RAD/Roboflow (commit {commit})")

    # 3) RS-386 / DNIT: rodovias brasileiras, câmera de veículo de inspeção
    sel = json.loads((RAIZ / "dados" / "selecao_rs386.json").read_text())["amostras"]
    arquivos = [f"Dataset/{a}/{a}_RAW.jpg" for grupo in sel.values() for a in grupo]
    url, _ = REPOS["rs386"]
    commit = git_sparse(url, dest / "rs386", arquivos)
    for grupo, rotulo in [("buraco", "DANO_PAVIMENTO"), ("trinca", "SEM_OCORRENCIA"), ("limpo", "SEM_OCORRENCIA")]:
        for a in sel[grupo]:
            add(dest / "rs386" / "Dataset" / a / f"{a}_RAW.jpg", "teste", "RS386_DNIT", rotulo, grupo, f"MIT (commit {commit})")

    # 4) Sprint 1: 8 imagens do Wikimedia + frames do vídeo do cruzamento
    s1 = RAIZ / "dados" / "sprint1"
    for nome, rotulo in SPRINT1.items():
        add(s1 / nome, "teste", "Sprint1", rotulo, nome, "Wikimedia Commons (ver CREDITOS.md)")
    for p in extrair_frames_video(s1 / "video_cruzamento_demo.webm", dest / "sprint1_frames"):
        add(p, "teste", "Sprint1_video", "SEM_OCORRENCIA", "cruzamento urbano, tráfego normal", "CC BY-SA 4.0")

    args.manifesto.parent.mkdir(parents=True, exist_ok=True)
    with open(args.manifesto, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(linhas[0]))
        w.writeheader()
        w.writerows(linhas)

    # resumo
    from collections import Counter
    c = Counter((l["conjunto"], l["fonte"], l["rotulo"]) for l in linhas)
    print(f"{len(linhas)} imagens no manifesto → {args.manifesto}")
    for (conj, fonte, rot), n in sorted(c.items()):
        print(f"  {conj:10s} {fonte:14s} {rot:20s} {n:4d}")


if __name__ == "__main__":
    main()
