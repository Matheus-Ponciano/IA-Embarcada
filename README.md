# Reconhecimento de Libras em Borda com XIAO ESP32S3 Sense

Sistema de reconhecimento de **15 sinais estáticos do alfabeto manual da Língua Brasileira de Sinais (Libras)** executado localmente em microcontrolador (**Edge AI**), utilizando a placa **Seeed Studio XIAO ESP32S3 Sense**, sensor de câmera **OV2640** e **TensorFlow Lite Micro** com quantização completa `INT8`.

---

## Visão Geral

Sistemas tradicionais de reconhecimento de língua de sinais baseados em redes neurais profundas costumam depender de servidores remotos, introduzindo latência de rede, consumo de banda e riscos à privacidade do usuário. Este projeto implementa todo o pipeline de inferência visual diretamente na borda:

* **Classes reconhecidas (15 letras):** `A, B, C, D, E, I, L, M, N, O, R, S, U, V, W`
* **Hardware alvo:** Seeed Studio XIAO ESP32S3 Sense (ESP32-S3 com OPI PSRAM e câmera OV2640)
* **Tamanho do modelo quantizado (`INT8`):** `364,9 KB` (`373.680 bytes` em memória Flash)
* **Acurácia (teste isolado ESP32, $n=175$):** `99,43%` (`174/175`)
* **Acurácia (conjunto completo ESP32, $n=871$):** `99,54%` (`867/871`)
* **Latência média em tempo real:** `~280 ms` por quadro (`~3,57 FPS`)

---

## Estrutura do Repositório

```text
IA-Embarcada/
├── ESPS3/
│   ├── CAMERA_CAPTURE/
│   │   ├── CAMERA_CAPTURE.ino        # Firmware Access Point para coleta de imagens BMP sem compressão
│   │   └── capture_page.h            # Interface web de captura e rotulação do dataset real
│   └── SLR_XIAO/
│       ├── SLR_XIAO.ino              # Firmware principal de inferência TFLite Micro e servidor web
│       └── Merged_model_data_rgb.h   # Modelo quantizado INT8 convertido em array C
├── Model Training/
│   ├── Datasets/
│   │   ├── Source/                   # Bases brutas (Brazilian-Sign-Language-Alphabet-Dataset, ESP32_Captures, etc.)
│   │   └── Processed/
│   │       ├── BSLAD_dataset_96x96_RGB_NP_raw/ # Recortes 96x96 extraídos do BSLAD por classe (A..W)
│   │       ├── crops_96x96/                    # Recortes 96x96 das capturas da ESP32 por classe
│   │       └── Merged_96x96/                   # Dataset consolidado (train/, val/, test_esp32/) com oversampling
│   ├── models/
│   │   ├── BSLAD_model_rgb.keras                  # Modelo base treinado em FP32 (1,37 MB)
│   │   ├── Merged_model_pruned_int8_rgb_NP.tflite # Modelo podado e quantizado INT8 (364,9 KB)
│   │   └── BSLAD_model_data_rgb.h                 # Header C exportado a partir do arquivo .tflite
│   ├── skin_bbox_out/
│   │   ├── crops_96x96/              # Saída de recortes 96x96 gerados pela segmentação de pele
│   │   ├── overlays/                 # Imagens de visualização das caixas delimitadoras detectadas
│   │   └── skin_bboxes.csv           # Coordenadas das bounding boxes extraídas por imagem
│   ├── process_dataset.py            # Extração e recorte de bounding boxes do dataset BSLAD (Pascal VOC)
│   ├── hand_detection.py             # Detecção de pele em YCrCb e recorte automático das capturas ESP32
│   ├── dataset_merging.py            # Fusão dos datasets com oversampling (6x) das amostras ESP32
│   └── model_training.ipynb          # Treinamento da CNN, pruning por magnitude, quantização INT8 e avaliação
└── README.md
```

---

## Pipeline de Desenvolvimento e Arquitetura

### 1. Aquisição e Pré-processamento dos Dados
* **Dataset Base (DB):** Imagens do *Brazilian Sign Language Alphabet Dataset* (BSLAD), recortadas a partir das anotações XML (Pascal VOC) via `process_dataset.py` e redimensionadas para `96x96x3` (RGB).
* **Dataset Real (DR):** `871` imagens capturadas diretamente pela câmera OV2640 da XIAO ESP32S3 Sense usando o firmware `CAMERA_CAPTURE.ino`. As mãos foram segmentadas automaticamente via `hand_detection.py` no espaço de cor **YCrCb** (`Y` $\in [20, 255]$, `Cr` $\in [128, 178]$, `Cb` $\in [73, 135]$) com operações morfológicas de abertura e fechamento.
* **Consolidação (`dataset_merging.py`):** Divisão estratificada do DR em treino (`65%`), validação (`15%`) e teste isolado (`20%` = `175` imagens). As amostras de treino do DR foram replicadas `6x` (`ESP32_REPEAT = 6`) e combinadas ao DB, totalizando `7.144` imagens de treino e `787` de validação.

### 2. Arquitetura da CNN (`ESP32_SLR_CNN`)
* **Entrada:** `96 x 96 x 3` (RGB normalizado em `[0, 1]` e quantizado para `int8`).
* **Extração de Características:** 4 blocos sequenciais de `Conv2D(3x3, same, use_bias=False)` + `BatchNormalization` + `ReLU` + `MaxPooling2D(2x2)` com `16`, `32`, `64` e `64` filtros (reduzindo a resolução espacial até `6x6x64 = 2.304` atributos).
* **Classificador:** `Flatten` $\rightarrow$ `Dense(128, ReLU)` $\rightarrow$ `Dropout(0.25)` $\rightarrow$ `Dense(15, Softmax)`.
* **Total de parâmetros:** `358.015` (`357.663` treináveis e `352` não treináveis).

### 3. Otimização para Borda
* **Data Augmentation Online:** Rotação ($\pm 21,6^\circ$), zoom ($-15\%$ a $+10\%$), brilho ($\pm 25\%$) e contraste ($\pm 20\%$) aplicados dinamicamente apenas no conjunto de treino.
* **Magnitude Pruning:** Ajuste fino por 8 épocas (`lr = 2e-4`) com agendamento polinomial cúbico, atingindo **24,9% de esparsidade** (`88.991` pesos zerados).
* **Quantização Pós-Treinamento (PTQ):** Conversão completa para `INT8` (`TFLITE_BUILTINS_INT8`) calibrada com 150 amostras representativas, reduzindo o tamanho do arquivo em **73,4%**.

---

## Execução Embarcada (`SLR_XIAO.ino`)

* **Captura e ROI:** A câmera opera em QVGA (`320x240`, `PIXFORMAT_RGB565`). Em tempo real, o firmware recorta a região central de `160x160` pixels (`x0=80, y0=40`), converte para RGB888, redimensiona para `96x96` e quantiza diretamente para `int8` (`scale = 0.0039215689`, `zero_point = -128`).
* **Runtime TFLite Micro:** Arena de tensores de `512 KB` alocada em **OPI PSRAM**, com `MicroMutableOpResolver<12>` registrando apenas os 12 operadores necessários ao grafo.
* **Pós-processamento:** Predições com probabilidade abaixo de `0.50` são classificadas como `Unknown`. Um filtro de **votação majoritária em janela deslizante de 5 quadros** (exigindo ao menos `3` concordâncias) estabiliza a saída exibida.

---

## Como Executar

### 1. Treinamento e Exportação do Modelo (Python)
Instale as dependências (`tensorflow`, `opencv-python`, `numpy`, `pandas`, `scikit-learn`, `matplotlib`, `pillow`) e execute o pipeline em `Model Training/`:

```bash
python process_dataset.py
python hand_detection.py --input <pasta_capturas_esp32> --output ./skin_bbox_out --save-crops --crop-size 96
python dataset_merging.py
```
Em seguida, execute as células de `model_training.ipynb` para treinar, podar, quantizar e exportar o cabeçalho C (`.h`).

### 2. Gravação do Firmware na XIAO ESP32S3 Sense
1. Abra `ESPS3/SLR_XIAO/SLR_XIAO.ino` na **Arduino IDE** (com o pacote de placas ESP32 e a biblioteca TensorFlow Lite Micro para ESP32 instalados).
2. Selecione a placa **XIAO_ESP32S3** e habilite **OPI PSRAM** em *Tools > PSRAM > OPI PSRAM*.
3. Compile e envie o firmware para a placa.

### 3. Acesso à Interface Web em Tempo Real
1. Conecte-se à rede Wi-Fi gerada pela placa:
   * **SSID:** `XIAO-SLR-AP`
   * **Senha:** `12345678`
2. Acesse `http://192.168.4.1/` no navegador para visualizar o fluxo de vídeo com a caixa guia central (`160x160`), a letra reconhecida, a confiança e a latência de inferência, além dos controles manuais/automáticos de exposição (AEC), ganho (AGC) e balanço de branco (AWB).

---

## Resultados

| Métrica | Modelo Base (FP32) | Modelo Otimizado (Pruned + INT8) |
| :--- | :---: | :---: |
| **Tamanho do arquivo** | 1,37 MB | **364,9 KB** (`373.680 B`) |
| **Esparsidade de pesos** | 0,0% | **24,9%** |
| **Acurácia — Teste isolado ESP32 ($n=175$)** | 99,43% (`174/175`) | **99,43%** (`174/175`) |
| **Acurácia — Total capturas ESP32 ($n=871$)** | — | **99,54%** (`867/871`) |
| **Latência de inferência embarcada** | — | **~280 ms** (`~3,57 FPS`) |
