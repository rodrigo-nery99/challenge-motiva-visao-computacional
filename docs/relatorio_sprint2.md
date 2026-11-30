# Relatório — Sprint 2: protótipo back-end do sistema de visão

**Projeto:** Plataforma inteligente de apoio às operações rodoviárias — Motiva · **Módulo:** Visão Computacional
**Data:** 27/11/2026 · **Código:** pacote `visao_motiva/` · **Avaliação:** `scripts/avaliar.py` → `resultados/`

---

## 1. Resumo

O protótipo recebe **uma imagem** e responde **se o operador do CCO deve ser notificado de uma possível ocorrência**. Ele implementa o fluxo da arquitetura da Sprint 1, de ponta a ponta: captura, pré-processamento, inferência, regras, pós-processamento, integração (API REST/WebSocket, textos para Voz e LLM) e validação humana. Tudo roda como serviço back-end, com persistência e testes automatizados.

A principal mudança em relação à PoC: a Sprint 1 mostrou que detectores COCO enxergam "carro" e "pessoa", mas não enxergam "acidente". Por isso o protótipo **combina duas evidências**:

1. **Detector YOLO11s**: objetos concretos (animal, pessoa, veículos), com posição na pista (ROI).
2. **Classificador de cena CLIP (zero-shot)**: compara a imagem inteira com frases de cada tipo de ocorrência ("a photo of a car on fire"…). Ocupa o lugar do bloco "classificador de evento" da arquitetura.

Um **motor de regras configurável** combina as duas evidências e decide, explicando os motivos.

| Avaliação no conjunto de **teste** (338 imagens, nenhuma usada para calibrar) | PoC Sprint 1 | **Protótipo** |
|---|---|---|
| Ocorrências notificadas (recall) | 29% (67/232) | **90% (209/232)** |
| Cenas normais sem alerta (especificidade) | 74% (78/106) | 31% (33/106) |
| Precisão dos alertas | 0,71 | 0,74 |
| F1 | 0,41 | **0,81** |
| Incêndios notificados | — | **21/21** |
| Latência (CPU 2 núcleos, sem GPU) | — | mediana 0,33 s de inferência · 0,4–0,9 s com evidência |

**Leitura honesta:** o protótipo perde muito menos ocorrências (recall de 0,29 para 0,90), mas ainda gera **muito falso alarme**. A especificidade de 0,31 vem principalmente de fotos de pavimento só com trincas (39 das 40 viraram alerta; seção 6.4). Sem esse grupo, a especificidade é 0,48. No desenho Human-in-the-Loop o falso alarme não vira registro errado, mas consome tempo do operador. Reduzir esses alarmes é o objetivo da próxima sprint (fine-tuning, seção 8).

---

## 2. Atendimento ao enunciado

| Pedido | Como foi atendido |
|---|---|
| Consolidar os **datasets** | Cada tipo de ocorrência em `config/ocorrencias.yaml` aponta os datasets da tabela da Sprint 1 que servirão para o fine-tuning. Quatro fontes públicas viraram um **conjunto de validação com 705 imagens**: CCTV Accident (dataset #12 da tabela), Road Anomaly Dataset, rodovias brasileiras RS-386/DNIT e as imagens e o vídeo da Sprint 1. O download é reprodutível (`scripts/baixar_dados_validacao.py`) |
| Consolidar o **fluxo proposto** | Um módulo por etapa da arquitetura (tabela no README). O contrato JSON do evento candidato é o da Sprint 1, ampliado |
| Consolidar o **código da PoC** | Interface única `Detector` e normalização de rótulos do Grounding DINO reaproveitadas. As regras da PoC evoluíram para `regras.py` (ROI, supressão, limiares). A regra de veículo parado foi refeita com as melhorias pedidas no relatório da Sprint 1. A PoC também virou o baseline da avaliação |
| **Classificar se é ocorrência ou não** | `ocorrencia_detectada` (a imagem mostra uma ocorrência?) e `notificar_operador` (é preciso abrir um alerta novo, ou ele já existe?) |
| **Protótipo back-end** | API FastAPI (12 rotas HTTP + WebSocket), CLI, SQLite, 25 testes automatizados, notebook para o Colab |

---

## 3. Arquitetura implementada

```mermaid
flowchart LR
    A[Imagem<br/>upload, CFTV, app, vídeo] --> B[Captura<br/>metadados da câmera, ROI]
    B --> C[Pré-processamento<br/>resize, qualidade, CLAHE]
    C --> D[Detector YOLO11s<br/>objetos COCO]
    C --> E[Cena CLIP zero-shot<br/>prob. por tipo]
    D --> F{Motor de regras<br/>fusão, ROI, supressão,<br/>limiares, severidade}
    E --> F
    F -- zona cinzenta --> G[Verificador<br/>Grounding DINO, opcional]
    G --> F
    F -- não --> H[Não notificar<br/>análise registrada]
    F -- sim --> I{Já existe alerta?<br/>mesma câmera + tipo, 5 min}
    I -- sim --> J[Agrupa no evento aberto]
    I -- não --> K[Evento PENDENTE_VALIDACAO<br/>anonimização + evidência]
    K --> L[API REST + WebSocket<br/>texto Voz, payload LLM]
    L --> M[Operador: Confirmar / Corrigir / Descartar]
    M --> N[(Ocorrências registradas<br/>+ auditoria)]
    M --> O[(Rótulos para retreino)]
```

### 3.1 Como a decisão é tomada (`regras.py`)

Para cada tipo de ocorrência:

1. **Gatilhos do detector**: classes do tipo com confiança mínima. Quando a câmera tem ROI, a detecção só vale se o **ponto de contato com o chão** (centro da base da caixa) estiver dentro da pista.
2. **Supressão**: um animal "dentro" da caixa de um veículo é descartado. Esse foi o falso positivo da Sprint 1: "dog" e "bird" inventados no carro em chamas.
3. **`requer_roi`** (pedestre): sem ROI cadastrada, uma pessoa na imagem não prova que há alguém **na pista**. Na Sprint 1, a regra "pessoa + veículo" disparava em quase toda cena.
4. **`requer_deteccao`** (animal, pedestre): o tipo só é sugerido se o detector confirmar o objeto. Na calibração, o CLIP confundia motos caídas com animais. Sem confirmação, só 50% da probabilidade conta como "anomalia genérica".
5. **Fusão por OU probabilístico**: `s(tipo) = 1 − (1 − p_cena) · (1 − 0,9 · conf_detector)`.
6. **Score da imagem** = `1 − (1 − Σ p_cena válidas) · Π (1 − 0,9 · conf_detector)`. A decisão é **notificar** se o score for ≥ 0,55 **ou** se um tipo passar do limiar próprio. Incêndio, que é crítico, notifica a partir de 0,30.
7. O **tipo sugerido** é o mais severo entre os que passaram. Os demais aparecem como secundários. A severidade (CRÍTICA → BAIXA) define a prioridade na fila do CCO.
8. Os **motivos** saem em texto para o operador, por exemplo: *"detector YOLO11s: 1x 'cow' (máx. 0,96)"* ou *"person (0,82) ignorado: fora da ROI da pista"*.

Os limiares, pesos, prompts e classes ficam em YAML: um tipo novo de ocorrência não exige mudança de código.

### 3.2 Outras peças do fluxo

| Peça | Implementação | Ligação com a Sprint 1 |
|---|---|---|
| Qualidade da imagem | Brilho, contraste e nitidez (variância do Laplaciano); CLAHE quando a imagem está escura ou sem contraste | "Realce para imagens noturnas ou com neblina" |
| Deduplicação | Mesma câmera + mesmo tipo em até 300 s → agrupa no evento aberto. Depois de um descarte, segura alertas iguais por 120 s | "O mesmo evento visto em vários frames gera um único alerta" |
| Anonimização (LGPD) | Rostos (Haar), placas (Haar, só dentro de veículos) e cabeça de cada pessoa detectada. O operador vê só a versão borrada; o original fica em área restrita | "Rostos e placas são borrados antes de exibir" |
| Integração | `texto_alerta` para o TTS, `payload_llm` (pedido de descrição + rascunho) e WebSocket `/v1/alertas` para o Front-End | Módulos LLM, Voz e Front-End |
| Human-in-the-Loop | CONFIRMAR ou CORRIGIR gravam em `ocorrencias_registradas` com auditoria (modelo, versão, operador, horário). DESCARTAR não grava e marca o falso positivo | "Nada é gravado sem a validação humana" |
| MLOps | `/v1/feedback/rotulos` exporta as decisões como rótulos; `/v1/metricas` mede taxa de aceitação e falsos positivos por câmera | "A decisão vira rótulo no data lake" |

### 3.3 Modelos avaliados e por que ficaram ligados ou desligados

| Modelo | Papel | Situação | Motivo |
|---|---|---|---|
| YOLO11s (COCO) | Detector principal | **Ligado** | Equilíbrio entre velocidade e precisão recomendado na Sprint 1 (s/m) |
| CLIP ViT-B/32 DataComp | Classificador de cena | **Ligado** | Na calibração, sozinho, chegou a 0,96 de recall, contra 0,32 da PoC |
| YOLOE-11s (open-vocab) | Classes por texto | Desligado | Na calibração: recall de 0,902 para 0,905, especificidade de 0,56 para 0,40 e latência dobrada (346 → 696 ms) |
| Grounding DINO-T | Verificador na zona cinzenta (score entre 0,40 e 0,55) | Desligado | Implementado, mas **não avaliado**: o Hugging Face não estava acessível no ambiente de desenvolvimento. Teste recomendado na GPU do Colab |

O YOLO-World da Sprint 1 continua suportado por `DetectorOpenVocab`. O YOLOE entrou no lugar dele por ser o sucessor da Ultralytics e baixar o encoder de texto do GitHub.

---

## 4. Datasets: consolidação e uso

| Fonte | Relação com a Sprint 1 | Perspectiva | Uso | Imagens |
|---|---|---|---|---|
| CCTV Accident Detection | Dataset **#12** da tabela | CFTV urbano | val → calibração · test → teste | 98 + 100 |
| Road Anomaly Dataset (RAD) | Complementa D-Fire (#13) e RDD2022 (#14) com acidentes, buracos e **veículos em chamas** | Variada | valid → calibração · test → teste | 269 + 138 |
| RS-386 / DNIT (Passos et al., 2020) | **Rodovias brasileiras**; mesma tarefa do RDD2022 (#14) | Veículo de inspeção | Teste: 40 com buraco, 40 só com trinca, 2 sem dano | 82 |
| Sprint 1 | Imagens do Wikimedia + vídeo | Variada / CFTV | Teste: 8 imagens + 10 frames do vídeo | 18 |

**Regra de ouro adotada:** prompts e regras foram definidos antes de qualquer medição. O limiar global e o peso da "anomalia genérica" foram escolhidos **apenas no conjunto de calibração**, pelo critério de maior acurácia balanceada com recall ≥ 0,90. O teste foi rodado uma vez, no final. Nenhum parâmetro mudou depois disso.

Os datasets de vídeo e os grandes (TAD, AI City, DoTA, D-Fire, RDD2022, ROADWork) exigem cadastro ou estão fora do GitHub. Eles ficam mapeados em `ocorrencias.yaml` como fonte do fine-tuning (seção 8).

---

## 5. Exemplos

| | |
|---|---|
| ![Incêndio](../resultados/exemplos/incendio_veiculo_evidencia.jpg) | ![Normal](../resultados/exemplos/rodovia_trafego_normal_evidencia.jpg) |
| Incêndio: CRÍTICA, prioridade 1. A placa foi borrada automaticamente | Tráfego normal: score 0,19 < 0,55, **não notifica**. Na Sprint 1, o Grounding DINO e o RT-DETR davam falso alarme aqui |
| ![Animal](../resultados/exemplos/animal_na_pista_evidencia.jpg) | ![ROI](../resultados/exemplos/acidente_atendimento_bombeiros_CAM-042_com_ROI.jpg) |
| Animal confirmado pelo detector (caixa vermelha = sustentou a decisão) | Câmera com ROI (linha verde): pessoas na pista → PEDESTRE_NA_VIA; pessoa fora da ROI ignorada; cabeças borradas |

Nas 8 imagens da Sprint 1, a decisão de notificar ficou certa em **8/8**. O tipo sugerido ficou certo em 6/8. Na PoC, o melhor modelo (Grounding DINO) acertava 6/8 e dava falso alarme no tráfego normal. Os dois erros de tipo do protótipo: bombeiros em atendimento → OBRA_SINALIZACAO (os coletes lembram trabalhadores de obra) e caminhão acidentado → OBSTACULO_NA_PISTA, com POSSIVEL_ACIDENTE como tipo secundário.

---

## 6. Avaliação

### 6.1 Resultado geral e comparação de variantes (teste)

![Comparação](../resultados/teste/comparacao_variantes.png)

| Variante (mesmas 338 imagens) | Recall | Especificidade | Precisão | F1 |
|---|---|---|---|---|
| PoC Sprint 1 (YOLO11 + regras originais) | 0,289 | 0,736 | 0,705 | 0,410 |
| Só detector (regras novas, sem cena) | 0,004 | 1,000 | 1,000 | 0,009 |
| Só cena (CLIP, sem confirmação do detector) | 0,944 | 0,217 | 0,725 | 0,820 |
| **Fusão (protótipo)** | **0,901** | **0,311** | **0,741** | **0,813** |

- A PoC só "acerta" quando há pessoa + veículo na cena, e por isso gera alerta em cena normal também.
- Sem a cena, o detector COCO não tem como reconhecer acidente, incêndio ou buraco. É a conclusão da Sprint 1, agora medida.
- A fusão troca um pouco de recall (0,944 → 0,901) por menos falso alarme (0,217 → 0,311). A confirmação por detector e a supressão funcionam, mas ainda não bastam.

Na calibração (367 imagens), a fusão ficou com recall de 0,902, especificidade de 0,558 e F1 de 0,913. A especificidade cai no teste porque o teste tem um tipo de negativo que a calibração não tinha: pavimento com trinca.

### 6.2 Por fonte (teste)

| Fonte | Imagens (pos/neg) | Recall | Especificidade | Leitura |
|---|---|---|---|---|
| RAD | 138 / 0 | 0,928 | — | Acidentes, incêndios e buracos bem reconhecidos |
| CCTV Accident | 47 / 53 | 0,723 | 0,396 | O mais difícil: câmera alta, acidente pequeno na imagem e rótulos ruidosos (6.4) |
| RS-386 / DNIT | 40 / 42 | 1,000 | 0,024 | Acha todos os buracos, mas também alerta em trincas |
| Sprint 1 (imagens) | 7 / 1 | 1,000 | 1,000 | 8/8 |
| Sprint 1 (frames do vídeo) | 0 / 10 | — | 1,000 | Cruzamento urbano com pedestres: nenhum falso alarme |

### 6.3 Por tipo de ocorrência (teste)

![Matriz](../resultados/teste/matriz_tipos.png)

| Rótulo | Imagens | Notificadas | Tipo certo | Tipo certo ou secundário |
|---|---|---|---|---|
| Incêndio | 21 | **21** | **21** | 21 |
| Possível acidente | 113 | 92 (81%) | 74 | 91 |
| Dano no pavimento | 96 | 94 | 60 | 72 |
| Animal na pista | 1 | 1 | 1 | 1 |
| Obra / sinalização | 1 | 1 | 1 | 1 |

A confusão mais comum é **buraco → "obstáculo na pista"** (34 casos). Para o operador, as duas pedem inspeção, mas o tipo errado manda o recurso errado (conservação × tráfego).

### 6.4 Análise dos erros

- **Trinca × buraco (41 dos 73 falsos alarmes).** As fotos da RS-386 são tiradas de cima, por um veículo de inspeção. Um asfalto remendado ou trincado parece "detrito" ou "buraco" para um modelo zero-shot. O relatório da Sprint 1 já previa: *"dano no pavimento exige fine-tuning dedicado (RDD2022)"*. Também convém separar esse fluxo (viatura de inspeção) do fluxo de CFTV.
- **CCTV Accident: rótulos por frame.** Muitos frames "Non Accident" são instantes antes da batida, com dois carros quase encostados. Ao revisar os falsos positivos da calibração, vários eram desse tipo. Os acidentes perdidos costumam ser pequenos em vista aérea ampla. Uma imagem isolada tem pouca informação; a solução é a regra temporal em vídeo.
- **Acidente perdido (21/113).** 13 dos 21 vêm do CCTV Accident, onde o veículo costuma ocupar pouco da imagem, e o CLIP trabalha com a imagem reduzida a 224×224. Os outros 8 são do RAD.

### 6.5 Robustez (120 imagens do teste com degradação sintética)

| Condição | Recall | Especificidade | CLAHE aplicado |
|---|---|---|---|
| Original | 0,892 | 0,324 | — |
| Noite (escurecido + ruído) | **0,687** | 0,486 | 120/120 |
| Neblina | 0,867 | 0,297 | 114/120 |
| Desfoque | 0,880 | 0,324 | 38/120 |

Neblina e desfoque quase não afetam. **À noite, o recall cai 20 pontos**, mesmo com o CLAHE aplicado em todas as imagens. Por isso o fine-tuning precisa de imagens noturnas (ACDC, DAWN, BDD100K e CCD, já mapeados na Sprint 1).

### 6.6 Sensibilidade ao limiar (informativa: o limiar NÃO foi trocado com base no teste)

| Limiar | Recall | Especificidade | Especificidade sem trincas |
|---|---|---|---|
| **0,55 (calibrado)** | 0,901 | 0,311 | 0,485 |
| 0,75 | 0,789 | 0,538 | 0,803 |
| 0,85 | 0,707 | 0,632 | 0,894 |

Fica o recado para a operação: o limiar é a alavanca entre "não perder ocorrência" e "não cansar o operador". A configuração permite ajustá-lo. O passo seguinte natural é um **limiar por câmera**, calibrado com os descartes do próprio operador (`/v1/metricas` já mede os falsos positivos por câmera).

### 6.7 Latência

| Medida (CPU de 2 núcleos, sem GPU) | Valor |
|---|---|
| Inferência (pré-processamento + YOLO11s + CLIP + regras), mediana | 327 ms (p95 463 ms) |
| Ponta a ponta na CLI (+ anonimização, evidência e gravação) | 0,4 a 0,9 s |
| Meta da arquitetura (frame → alerta) | < 2 s ✅ |

---

## 7. Vídeo: regra de veículo parado

As melhorias pedidas no relatório da Sprint 1 foram implementadas:
1. **ROI da pista** por câmera.
2. **Limiar por câmera** (60 s por padrão).
3. **Deslocamento relativo** ao tamanho da caixa.
4. Caixas cortadas pela borda do quadro são ignoradas.

| Configuração (vídeo do cruzamento da Sprint 1) | Alertas |
|---|---|
| Sprint 1 (sem ROI, 10 s, 8 px) | 1 falso alarme (carro esperando o semáforo) |
| Protótipo com ROI + 60 s | **0** |
| Demonstração do mecanismo: sem ROI, 5 s | 2 (ônibus ID 122, carro ID 10), cada um com evento, evidência e deduplicação |

![Veículo parado](../resultados/exemplos/video_veiculo_parado_demo_limiar5s.jpg)

---

## 8. Limitações e próximos passos

**Limitações conhecidas**
- **Falso alarme alto** (especificidade 0,31 no teste), concentrado em pavimento e em CFTV urbano.
- Uma imagem isolada não tem contexto temporal: uma batida fica parecida com dois carros próximos.
- O teste tem só 1 imagem de animal e 1 de obra. Pedestre na via não foi avaliado, porque exige uma câmera com ROI e não há dataset público de CFTV de concessionária brasileira (lacuna já apontada na Sprint 1).
- Anonimização por Haar: perde placas de ônibus e rostos pequenos ou de perfil. Precisa de um detector dedicado de rosto e placa.
- A deduplicação é por câmera + tipo. Dois veículos parados diferentes na mesma câmera em menos de 5 minutos viram um único alerta.
- Licenças: Ultralytics é AGPL-3.0, e os datasets são de uso em pesquisa. É a mesma ressalva jurídica da Sprint 1.

**Próximos passos sugeridos**

| # | Atividade | Critério de sucesso |
|---|---|---|
| 1 | Fine-tuning do YOLO11 com D-Fire, RDD2022, ROADWork e TAD (classes fogo, fumaça, buraco, cone e veículo acidentado) | Especificidade ≥ 0,70 com recall ≥ 0,85 no mesmo conjunto de teste |
| 2 | Confirmação temporal: exigir a ocorrência em N de M frames antes de alertar | Reduzir à metade os falsos alarmes em CFTV |
| 3 | Limiar por câmera usando os descartes do operador (`/v1/feedback/rotulos`) | Menos de 1 falso alarme por câmera a cada 8 h |
| 4 | Avaliar o verificador Grounding DINO na zona cinzenta (GPU do Colab) | Ganho de especificidade sem perder recall |
| 5 | Produção: PostgreSQL, fila Kafka, ONNX/TensorRT, detector de rosto e placa | < 50 ms por frame no edge |
| 6 | Integração real com os módulos LLM, Voz e Front-End usando `payload_llm`, `texto_alerta` e o WebSocket | Fluxo completo até a validação do operador |

---

### Anexo — arquivos de resultado
- `resultados/teste/metricas.json`, `predicoes.csv`: métricas e a decisão para cada imagem do teste, com tipo, score e primeiro motivo.
- `resultados/calibracao/metricas.json`: varredura de limiares e escolha do 0,55. `metricas_openvocab.json` traz a avaliação do YOLOE.
- `resultados/*/cache_inferencia.json`: saídas dos modelos por imagem, para recalcular as métricas sem rodar os modelos.
- `docs/exemplo_evento_candidato.json` e `docs/exemplo_payload_llm.json`: exemplos reais gerados pela API.
