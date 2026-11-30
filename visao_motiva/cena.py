"""Etapa 3.4 — classificador de evento por cena (CLIP zero-shot).

Por que existe: na Sprint 1, detectores COCO viram "car" e "person" num acidente e não perceberam o acidente;
o Grounding DINO acertou mais, mas é lento e gera falso alarme. O CLIP olha a imagem inteira e compara com
frases ("a photo of a car on fire", "a photo of normal traffic on a highway"...) definidas em ocorrencias.yaml.
Não precisa de treino: para incluir um tipo novo basta escrever os prompts.

Técnica: "prompt ensembling" — cada tipo é a média normalizada dos embeddings de vários prompts; as similaridades
com a imagem passam por softmax (incluindo SEM_OCORRENCIA), virando uma distribuição de probabilidade.
Pesos: CLIP ViT-B/32 treinado no DataComp, em TorchScript, distribuído pela Ultralytics (GitHub).
"""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

NORMAL = "SEM_OCORRENCIA"


URL_PESOS = "https://github.com/ultralytics/assets/releases/download/v8.4.0/{}"


def baixar_pesos_clip(pesos: Path) -> Path:
    """Baixa o TorchScript do CLIP para `pesos/` (tenta o downloader da Ultralytics e, se falhar, a URL fixa)."""
    if pesos.exists():
        return pesos
    pesos.parent.mkdir(parents=True, exist_ok=True)
    try:
        from ultralytics.utils.downloads import attempt_download_asset
        attempt_download_asset(str(pesos))
    except Exception:
        pass
    if not pesos.exists():
        import urllib.request
        urllib.request.urlretrieve(URL_PESOS.format(pesos.name), pesos)
    return pesos


class ClassificadorCena:
    def __init__(self, nome: str, pesos: Path, prompts_por_tipo: dict[str, list[str]], escala_logit: float = 100.0):
        import torch
        try:
            import clip  # tokenizador do CLIP (pip install git+https://github.com/ultralytics/CLIP.git)
        except ImportError as e:
            raise ImportError("instale o tokenizador: pip install git+https://github.com/ultralytics/CLIP.git") from e
        self.nome = nome
        self.torch = torch
        self.tokenizar = lambda textos: clip.tokenize(textos, truncate=True)
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        carregar = getattr(torch.jit, "load", None) or torch.jit._serialization.load
        self.modelo = carregar(str(baixar_pesos_clip(pesos)), map_location=self.device).float().eval()
        if not hasattr(self.modelo, "encode_image"):
            raise RuntimeError(f"{pesos.name} não tem encoder de imagem; use clip_b32_datacomp.ts")
        self.escala = escala_logit
        self.tipos = list(prompts_por_tipo)
        emb = []
        with torch.no_grad():
            for t in self.tipos:
                e = self.modelo(self.tokenizar(prompts_por_tipo[t]).to(self.device)).float()
                e = (e / e.norm(dim=-1, keepdim=True)).mean(0)
                emb.append(e / e.norm())
        self.texto = torch.stack(emb)                                # (n_tipos, d)

    def _preprocessar(self, img_bgr: np.ndarray):
        # mesmo pré-processamento da Ultralytics para este TorchScript: Resize 224x224 (PIL, com antialias) + ToTensor;
        # a normalização de média/desvio está embutida no modelo. Trocar o resize muda as probabilidades.
        from PIL import Image
        from torchvision import transforms as T
        if not hasattr(self, "_tf"):
            self._tf = T.Compose([T.Resize((224, 224)), T.ToTensor()])
        pil = Image.fromarray(cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB))
        return self._tf(pil).unsqueeze(0).to(self.device)

    def classificar(self, img_bgr: np.ndarray) -> dict:
        with self.torch.no_grad():
            f = self.modelo.encode_image(self._preprocessar(img_bgr)).float()
        f = f / f.norm(dim=-1, keepdim=True)
        p = (self.escala * f @ self.texto.T).softmax(-1)[0].tolist()
        probs = {t: round(v, 4) for t, v in zip(self.tipos, p)}
        top = sorted(probs.items(), key=lambda kv: -kv[1])[:3]
        return {"modelo": self.nome, "probabilidades": probs, "top": [{"tipo": t, "prob": v} for t, v in top]}


def prompts_da_config(ocorrencias_cfg: dict) -> dict[str, list[str]]:
    prompts = {NORMAL: ocorrencias_cfg["cena_normal"]["prompts"]}
    for tipo, d in ocorrencias_cfg["ocorrencias"].items():
        if d.get("cena", {}).get("prompts"):
            prompts[tipo] = d["cena"]["prompts"]
    return prompts
