"""Etapa 3.2 — detecção de objetos. Interface única: qualquer modelo devolve `list[Deteccao]`.

- `DetectorYOLO`: detector principal (YOLO11, classes COCO). Rápido, roda 24h no edge.
- `DetectorOpenVocab`: classes definidas por texto (YOLOE ou YOLO-World). Opcional.
- `DetectorGroundingDINO`: verificador sob demanda (Hugging Face). Opcional, só na zona cinzenta.

Os pesos da Ultralytics são baixados do GitHub na primeira execução para a pasta `pesos/`.
"""
from __future__ import annotations

import contextlib
import os
from pathlib import Path

import numpy as np

from .dominio import Deteccao

# Grounding DINO às vezes junta frases do prompt num rótulo só ("crashed car police car").
# Normaliza para a classe mais específica presente no rótulo (mesma lógica da PoC da Sprint 1).
PRIORIDADE_ROTULOS = ["fire truck", "fire", "smoke", "crashed car", "overturned vehicle", "damaged truck", "tow truck",
                      "ambulance", "police car", "traffic cone", "road barrier", "pothole", "debris",
                      "cow", "horse", "dog", "motorcycle", "bicycle", "truck", "bus", "car", "person"]


def normalizar_rotulo(rotulo: str) -> str | None:
    rotulo = rotulo.lower().strip()
    for p in PRIORIDADE_ROTULOS:
        if p in rotulo:
            return "debris on road" if p == "debris" else p
    return None


@contextlib.contextmanager
def no_diretorio(pasta: Path):
    """Alguns pesos auxiliares (ex.: encoder de texto do YOLOE) são baixados no diretório atual."""
    anterior = Path.cwd()
    pasta.mkdir(parents=True, exist_ok=True)
    os.chdir(pasta)
    try:
        yield
    finally:
        os.chdir(anterior)


def _dispositivo():
    import torch
    return 0 if torch.cuda.is_available() else "cpu"


class Detector:
    nome = "detector"

    def detectar(self, img: np.ndarray) -> list[Deteccao]:
        raise NotImplementedError


class DetectorYOLO(Detector):
    def __init__(self, nome: str, pesos: Path, conf: float = 0.25, imgsz: int = 640):
        from ultralytics import YOLO
        pesos.parent.mkdir(parents=True, exist_ok=True)
        self.nome, self.conf, self.imgsz = nome, conf, imgsz
        self.modelo = YOLO(str(pesos))
        self.device = _dispositivo()

    def _converter(self, r) -> list[Deteccao]:
        return [Deteccao(r.names[int(c)], round(float(s), 3), [round(float(v), 1) for v in b], modelo=self.nome)
                for b, s, c in zip(r.boxes.xyxy.tolist(), r.boxes.conf.tolist(), r.boxes.cls.tolist())]

    def detectar(self, img: np.ndarray) -> list[Deteccao]:
        r = self.modelo.predict(img, conf=self.conf, imgsz=self.imgsz, device=self.device, verbose=False)[0]
        return self._converter(r)

    def rastrear(self, img: np.ndarray) -> list[Deteccao]:
        """Detecção + ByteTrack (IDs persistentes entre frames), usado na regra de veículo parado."""
        r = self.modelo.track(img, persist=True, tracker="bytetrack.yaml", conf=self.conf, imgsz=self.imgsz,
                              device=self.device, verbose=False)[0]
        dets = self._converter(r)
        if r.boxes.id is not None:
            for d, tid in zip(dets, r.boxes.id.int().tolist()):
                d.track_id = tid
        return dets

    def reiniciar_rastreador(self):
        self.modelo.predictor = None


class DetectorOpenVocab(DetectorYOLO):
    """YOLOE (encoder de texto MobileCLIP) ou YOLO-World (CLIP). As classes vêm do vocabulário da config."""

    def __init__(self, nome: str, pesos: Path, vocabulario: list[str], conf: float = 0.25, imgsz: int = 640):
        from ultralytics import YOLOE, YOLOWorld
        pesos.parent.mkdir(parents=True, exist_ok=True)
        self.nome, self.conf, self.imgsz = nome, conf, imgsz
        self.device = _dispositivo()
        with no_diretorio(pesos.parent):
            if "yoloe" in pesos.name.lower():
                self.modelo = YOLOE(str(pesos))
                self.modelo.set_classes(vocabulario, self.modelo.get_text_pe(vocabulario))
            else:
                self.modelo = YOLOWorld(str(pesos))
                self.modelo.set_classes(vocabulario)

    def detectar(self, img: np.ndarray) -> list[Deteccao]:
        dets = super().detectar(img)
        for d in dets:
            d.classe = normalizar_rotulo(d.classe) or d.classe
        return dets


class DetectorGroundingDINO(Detector):
    """Verificador open-vocabulary de referência (Sprint 1: melhor acerto, porém ~90x mais lento que o YOLO11n)."""

    def __init__(self, nome: str, model_id: str, vocabulario: list[str], conf: float = 0.35, text_conf: float = 0.25):
        import torch
        from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor
        self.nome, self.conf, self.text_conf = nome, conf, text_conf
        self.torch_device = "cuda" if torch.cuda.is_available() else "cpu"
        self.proc = AutoProcessor.from_pretrained(model_id)
        self.modelo = AutoModelForZeroShotObjectDetection.from_pretrained(model_id).to(self.torch_device).eval()
        self.texto = ". ".join(vocabulario) + "."

    def detectar(self, img: np.ndarray) -> list[Deteccao]:
        import cv2
        import torch
        from PIL import Image
        pil = Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
        inp = self.proc(images=pil, text=self.texto, return_tensors="pt").to(self.torch_device)
        with torch.no_grad():
            out = self.modelo(**inp)
        r = self.proc.post_process_grounded_object_detection(
            out, inp.input_ids, threshold=self.conf, text_threshold=self.text_conf, target_sizes=[pil.size[::-1]])[0]
        rotulos = r.get("text_labels", r["labels"])
        return [Deteccao(c, round(float(s), 3), [round(float(v), 1) for v in b], modelo=self.nome)
                for b, s, l in zip(r["boxes"].tolist(), r["scores"].tolist(), rotulos) if (c := normalizar_rotulo(str(l)))]
