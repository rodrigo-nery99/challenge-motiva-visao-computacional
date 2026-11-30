# 🚦 Motiva · Serviço de Visão Computacional — Sprint 2

Protótipo **back-end** do módulo de visão da Plataforma de Operações Rodoviárias (desafio Motiva · FIAP).
Uma imagem é enviada para uma rotina que responde **se o operador do CCO deve ser notificado de uma possível ocorrência**: acidente, incêndio, animal na pista, pedestre, obstáculo, buraco, obra ou ocorrência em atendimento.

```text
$ python -m visao_motiva analisar dados/sprint1/incendio_veiculo.jpg --camera CAM-042

incendio_veiculo.jpg
  ocorrência detectada : SIM
  notificar operador   : SIM
  tipo sugerido        : INCENDIO · severidade CRITICA · prioridade 1
  score de ocorrência  : 1.00 (limiar 0.55)
    · classificador de cena: 100% para 'INCENDIO'
  texto para voz       : Atenção: possível incêndio em km 123,4, sentido sul, SP-XXX. Severidade crítica...
```

> **Human-in-the-Loop:** o sistema só **sugere**. Todo alerta nasce como `PENDENTE_VALIDACAO` e só vira ocorrência registrada depois que o operador confirma ou corrige.

---

## Sumário
1. [Como funciona](#-como-funciona)
2. [Pré-requisitos](#-pré-requisitos)
3. [Instalação](#-instalação)
4. [Como rodar](#-como-rodar)
   - [Linha de comando (CLI)](#1-linha-de-comando-cli)
   - [API REST + Swagger](#2-api-rest--swagger)
   - [Vídeo: veículo parado](#3-vídeo-veículo-parado)
   - [Google Colab](#4-google-colab)
5. [Testes automatizados](#-testes-automatizados)
6. [Reproduzir a avaliação](#-reproduzir-a-avaliação)
7. [Configuração](#️-configuração)
8. [Rotas da API](#-rotas-da-api)
9. [Resultados](#-resultados)
10. [Estrutura do projeto](#-estrutura-do-projeto)
11. [Solução de problemas](#-solução-de-problemas)
12. [Créditos](#-créditos)

---

## 🧠 Como funciona

O fluxo segue a arquitetura definida na Sprint 1:

```mermaid
flowchart LR
    A[Imagem] --> B[Captura<br/>metadados da câmera]
    B --> C[Pré-processamento<br/>qualidade + CLAHE]
    C --> D[YOLO11s<br/>objetos]
    C --> E[CLIP zero-shot<br/>tipo de cena]
    D --> F{Motor de regras<br/>fusão, ROI, limiares}
    E --> F
    F -- não --> G[Não notificar]
    F -- sim --> H{Já existe alerta?}
    H -- sim --> I[Agrupa no evento aberto]
    H -- não --> J[Evento PENDENTE_VALIDACAO<br/>anonimização + evidência]
    J --> K[API REST + WebSocket]
    K --> L[Operador valida]
```

- **YOLO11s** encontra objetos concretos (veículos, pessoas, animais) e onde eles estão na pista.
- **CLIP (zero-shot)** compara a imagem inteira com frases como *"a photo of a car on fire"* ou *"a photo of normal traffic"*, sem precisar de treino.
- O **motor de regras** combina as duas evidências, descarta falsos positivos conhecidos, aplica a área da pista cadastrada para cada câmera (ROI) e decide, explicando os motivos.
- **Pós-processamento:** um alerta por ocorrência (deduplicação), rostos e placas borrados (LGPD), imagem de evidência anotada, texto para o módulo de Voz e payload para o módulo LLM.

---

## 📋 Pré-requisitos

| Item | Versão / observação |
|---|---|
| Python | **3.10 a 3.13** (testado em 3.13) |
| Git | Necessário: o tokenizador do CLIP é instalado direto do GitHub |
| Espaço em disco | ~3 GB (PyTorch + pesos dos modelos) |
| Internet | Só na primeira execução, para baixar os pesos (~310 MB) |
| GPU | **Opcional.** Roda em CPU com cerca de 0,3 a 0,9 s por imagem |

---

## 📦 Instalação

### Windows (PowerShell)

```powershell
git clone https://github.com/<seu-usuario>/<seu-repositorio>.git
cd <seu-repositorio>

python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

> Se aparecer *"execução de scripts foi desabilitada"* ao ativar o venv, rode antes:
> `Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass`

### Linux / macOS

```bash
git clone https://github.com/<seu-usuario>/<seu-repositorio>.git
cd <seu-repositorio>

python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### Pesos dos modelos

Você não precisa baixar nada à mão. Na **primeira execução**, os pesos são baixados automaticamente para a pasta `pesos/`:

| Arquivo | Tamanho | Origem |
|---|---|---|
| `yolo11s.pt` | 18 MB | GitHub da Ultralytics |
| `clip_b32_datacomp.ts` | 289 MB | GitHub da Ultralytics |
| `haar/*.xml` | 1 MB | GitHub do OpenCV (anonimização) |

---

## ▶️ Como rodar

### 1. Linha de comando (CLI)

```bash
# Uma imagem (upload avulso)
python -m visao_motiva analisar dados/sprint1/animal_na_pista.jpg

# Todas as imagens de exemplo, salvando a imagem anotada de cada uma
python -m visao_motiva analisar dados/sprint1/*.jpg --evidencias saida/

# Como câmera cadastrada (traz km, sentido e rodovia, e usa a ROI da pista)
python -m visao_motiva analisar dados/sprint1/incendio_veiculo.jpg --camera CAM-042

# Resultado completo em JSON
python -m visao_motiva analisar dados/sprint1/buraco_pavimento.jpg --json

# Fila de eventos e validação pelo operador
python -m visao_motiva eventos
python -m visao_motiva validar <event_id> --operador op-0042 --decisao CONFIRMAR
```

> No **PowerShell**, o curinga `*.jpg` não é expandido. Liste os arquivos ou use:
> `python -m visao_motiva analisar (Get-ChildItem dados\sprint1\*.jpg).FullName --evidencias saida`

### 2. API REST + Swagger

```bash
python -m visao_motiva servir                # porta 8000
python -m visao_motiva servir --porta 8001   # outra porta
```

Quando aparecer `Application startup complete`, abra no navegador:

👉 **http://localhost:8000/docs**

> O terminal mostra `http://0.0.0.0:8000`, mas esse endereço não abre no navegador do Windows. Use **`localhost`**.

#### Testando pelo Swagger (sem código)

1. **POST `/v1/analises`** → *Try it out* → escolha uma imagem de `dados/sprint1/` → em `camera_id` digite `CAM-042` → *Execute*.
   A resposta mostra `ocorrencia_detectada`, `notificar_operador`, `tipo_sugerido` e os `motivos`.
2. **GET `/v1/eventos`** → *Execute*: fila de alertas pendentes. Copie um `event_id`.
3. **GET `/v1/eventos/{event_id}/evidencia`**: imagem anotada, com rostos e placas borrados.
4. **POST `/v1/eventos/{event_id}/validacao`**, com este corpo:
   ```json
   { "operador_id": "op-0042", "decisao": "CONFIRMAR" }
   ```
   As decisões possíveis são `CONFIRMAR`, `CORRIGIR` (com `"corrigido_para": "POSSIVEL_ACIDENTE"`) e `DESCARTAR`.
5. **GET `/v1/ocorrencias`** mostra o registro definitivo, com auditoria. **GET `/v1/metricas`** mostra a taxa de aceitação e os falsos positivos por câmera.

#### Testando por linha de comando

Linux / macOS / Git Bash:
```bash
curl -X POST localhost:8000/v1/analises -F "imagem=@dados/sprint1/incendio_veiculo.jpg" -F "camera_id=CAM-042"
curl localhost:8000/v1/eventos
curl -X POST localhost:8000/v1/eventos/<event_id>/validacao \
     -H "Content-Type: application/json" -d '{"operador_id":"op-0042","decisao":"CONFIRMAR"}'
```

Windows PowerShell (use `curl.exe`, porque `curl` sozinho é outro comando no PowerShell):
```powershell
curl.exe -X POST localhost:8000/v1/analises -F "imagem=@dados/sprint1/incendio_veiculo.jpg" -F "camera_id=CAM-042"
curl.exe localhost:8000/v1/eventos
```

Python:
```python
import requests

with open("dados/sprint1/animal_na_pista.jpg", "rb") as f:
    r = requests.post("http://localhost:8000/v1/analises",
                      files={"imagem": f}, data={"camera_id": "CAM-117"}).json()

print(r["notificar_operador"], r["decisao"]["tipo_sugerido"])
print(r["texto_alerta"])
```

#### Alertas em tempo real (WebSocket)

O Front-End do CCO conecta em `ws://localhost:8000/v1/alertas` e recebe cada alerta novo como JSON (`NOVO_ALERTA`, `ALERTA_ATUALIZADO`, `EVENTO_VALIDADO`).

Para parar o servidor: `Ctrl + C`. Para zerar eventos e histórico, apague a pasta `armazenamento/`.

### 3. Vídeo: veículo parado

Regra temporal com rastreamento (ByteTrack), ROI da pista e limiar de tempo por câmera:

```bash
# Configuração de produção (ROI + 60 s): no vídeo de exemplo não há veículo parado na pista
python -m visao_motiva analisar-video dados/sprint1/video_cruzamento_demo.webm --camera CAM-DEMO-CRUZAMENTO

# Demonstração do mecanismo (sem ROI, limiar de 5 s)
python -m visao_motiva analisar-video dados/sprint1/video_cruzamento_demo.webm --camera CAM-SEM-ROI --limiar-parado 5 --evidencias saida/
```

Também aceita stream RTSP no lugar do arquivo (`rtsp://...`).

### 4. Google Colab

Abra `notebooks/Sprint2_Prototipo_Colab.ipynb` no Colab, envie o `.zip` do projeto quando o notebook pedir e execute as células em ordem. O notebook instala as dependências, analisa as imagens, sobe a API, simula o operador e roda a regra de vídeo.

---

## ✅ Testes automatizados

```bash
python -m pytest -q tests
```

São 25 testes: regras de decisão, ROI, supressão de falsos positivos, deduplicação, Human-in-the-Loop, API e WebSocket. Eles usam modelos falsos, então rodam em ~2 s e **não precisam dos pesos**.

---

## 📊 Reproduzir a avaliação

```bash
# 1. Baixa 705 imagens públicas (git sparse, só os arquivos necessários) e gera o manifesto
python scripts/baixar_dados_validacao.py

# 2. Escolhe o limiar de decisão usando SÓ o conjunto de calibração
python scripts/avaliar.py --conjunto calibracao --calibrar

# 3. Métricas finais no conjunto de teste (+ noite / neblina / desfoque sintéticos)
python scripts/avaliar.py --conjunto teste --robustez
```

Os arquivos `resultados/*/cache_inferencia.json` já vêm no repositório. Com eles, o script recalcula as métricas **sem rodar os modelos de novo**.

---

## ⚙️ Configuração

Tudo que muda a decisão fica em YAML, sem mexer no código:

| Arquivo | O que controla |
|---|---|
| `config/ocorrencias.yaml` | Tipos de ocorrência, severidade, frases do CLIP, classes do detector, limiares e datasets de cada tipo |
| `config/cameras.yaml` | Câmeras cadastradas (km, sentido, rodovia) e **ROI da pista** em coordenadas normalizadas (0 a 1) |
| `config/config.yaml` | Modelos ligados ou desligados, pré-processamento, deduplicação, anonimização e webhook |

Exemplos:
- **Deixar o sistema mais ou menos sensível:** altere `decisao.limiar_global` em `ocorrencias.yaml` (padrão `0.55`).
- **Cadastrar uma câmera nova:** adicione um bloco em `cameras.yaml`, com `km`, `sentido`, `rodovia` e `roi_pista`.
- **Ligar o detector open-vocabulary (YOLOE):** `detector_open_vocab.habilitado: true` em `config.yaml`.
- **Ligar o verificador Grounding DINO:** `pip install transformers` e `verificador.habilitado: true` (recomendado com GPU).

Para usar outro arquivo de configuração: `python -m visao_motiva --config caminho/config.yaml servir`.

---

## 🔌 Rotas da API

| Método | Rota | Descrição |
|---|---|---|
| GET | `/health` | Status do serviço e modelos carregados |
| GET | `/v1/config` | Regras, limiares, tipos de ocorrência e câmeras |
| POST | `/v1/analises` | Analisa uma imagem (multipart): `imagem`, `camera_id`, `timestamp`, `fonte`, `km`, `sentido`, `rodovia` |
| POST | `/v1/analises/base64` | O mesmo, com a imagem em base64 num JSON |
| GET | `/v1/eventos` | Fila de alertas (padrão: pendentes, mais urgentes primeiro) |
| GET | `/v1/eventos/{id}` | Evento completo (contrato JSON da arquitetura) |
| GET | `/v1/eventos/{id}/evidencia` | Imagem anotada e anonimizada |
| GET | `/v1/eventos/{id}/llm` | Payload pronto para o módulo LLM |
| POST | `/v1/eventos/{id}/validacao` | Decisão do operador: `CONFIRMAR`, `CORRIGIR` ou `DESCARTAR` |
| GET | `/v1/ocorrencias` | Ocorrências registradas (só após validação), com auditoria |
| GET | `/v1/metricas` | Taxa de aceitação, falsos positivos por câmera, latência |
| GET | `/v1/feedback/rotulos` | Decisões do operador exportadas como rótulos para retreino |
| WS | `/v1/alertas` | Alertas em tempo real |

Exemplos reais de saída: [`docs/exemplo_evento_candidato.json`](docs/exemplo_evento_candidato.json) e [`docs/exemplo_payload_llm.json`](docs/exemplo_payload_llm.json).

---

## 📈 Resultados

Avaliação em 338 imagens de **teste**, que não foram usadas para calibrar nada:

| Métrica | PoC Sprint 1 | **Protótipo Sprint 2** |
|---|---|---|
| Ocorrências que geraram alerta (recall) | 29% | **90%** |
| Incêndios detectados | — | **21 / 21** |
| Cenas normais sem alerta (especificidade) | 74% | 31% |
| F1 | 0,41 | **0,81** |
| Latência (CPU, sem GPU) | — | ~0,3 s de inferência |

**Ponto de atenção:** o protótipo ainda gera muito alarme falso, principalmente em fotos de asfalto só com trincas, que o modelo confunde com buracos. A análise completa, com erros, robustez e próximos passos, está em [`docs/relatorio_sprint2.md`](docs/relatorio_sprint2.md).

---

## 📁 Estrutura do projeto

```text
├── config/
│   ├── config.yaml            # modelos, pré-processamento, deduplicação, anonimização
│   ├── ocorrencias.yaml       # taxonomia de ocorrências, frases do CLIP, limiares, datasets
│   └── cameras.yaml           # câmeras cadastradas e ROI da pista
├── visao_motiva/              # pacote do serviço (um módulo por etapa da arquitetura)
│   ├── captura.py             # 1-2. captura e ingestão
│   ├── qualidade.py           # 3.1 pré-processamento (qualidade, CLAHE)
│   ├── detectores.py          # 3.2 YOLO11, YOLOE/YOLO-World, Grounding DINO
│   ├── rastreamento.py        # 3.3 ByteTrack + regra de veículo parado
│   ├── cena.py                # 3.4 classificador de cena (CLIP zero-shot)
│   ├── regras.py              # 3.5 motor de regras e decisão
│   ├── pos_processamento.py   # 4. evento JSON, anonimização, evidência
│   ├── repositorio.py         # 4/6. SQLite, deduplicação, Human-in-the-Loop
│   ├── integracao.py          # 5. texto para Voz, payload LLM, WebSocket/webhook
│   ├── pipeline.py            # orquestra o fluxo completo
│   ├── api.py                 # FastAPI
│   └── __main__.py            # CLI
├── scripts/
│   ├── baixar_dados_validacao.py
│   └── avaliar.py
├── tests/                     # 25 testes (pytest)
├── dados/
│   ├── sprint1/               # imagens e vídeo de exemplo
│   ├── manifesto_validacao.csv
│   └── selecao_rs386.json
├── resultados/                # métricas, predições, gráficos e exemplos anotados
├── docs/                      # relatório da Sprint 2 e exemplos de JSON
├── notebooks/                 # notebook para o Google Colab
└── requirements.txt
```

Pastas geradas em tempo de execução, fora do Git (`.gitignore`): `pesos/`, `armazenamento/` e `dados/externos/`.

---

## 🛠️ Solução de problemas

| Problema | Solução |
|---|---|
| `AttributeError: module 'cv2' has no attribute 'CascadeClassifier'` | O OpenCV 5 tirou essa função do pacote principal. Rode `pip uninstall -y opencv-python opencv-python-headless` e depois `pip install "opencv-python>=4.7,<5"` |
| `http://0.0.0.0:8000` não abre no navegador | Use **http://localhost:8000/docs** |
| `ModuleNotFoundError: No module named 'clip'` | `pip install git+https://github.com/ultralytics/CLIP.git` (precisa do Git instalado) |
| Primeira execução demora | O sistema está baixando os pesos (~310 MB). Das próximas vezes, carrega direto da pasta `pesos/` |
| `address already in use` / porta ocupada | `python -m visao_motiva servir --porta 8001` |
| Venv não ativa no PowerShell | `Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass` |
| Quero zerar os eventos | Pare o servidor e apague a pasta `armazenamento/` |
| `*.jpg` não funciona no PowerShell | `python -m visao_motiva analisar (Get-ChildItem dados\sprint1\*.jpg).FullName` |

---

## 📚 Créditos

- **Imagens da Sprint 1:** Wikimedia Commons (ver `dados/sprint1/CREDITOS.md`).
- **Conjuntos de validação:** *Accident Detection From CCTV Footage* (Kaggle), *Road Anomaly Dataset* e *Cracks and Potholes in Road Images* (Passos et al., 2020, imagens do DNIT, licença MIT).
- **Modelos:** Ultralytics YOLO11 / YOLOE (AGPL-3.0) e CLIP ViT-B/32 DataComp.

Projeto acadêmico, desenvolvido para o desafio Motiva da FIAP. Integrantes em [`Integrantes.txt`](Integrantes.txt).