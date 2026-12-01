# SDP — Sistema de Detecção de Produtos

## 1. Apresentação

Backend do TCC *Sistemas de Detecção de Produtos Utilizando Visão Computacional e Redes Neurais Convolucionais*
(Universidade de Uberaba). Câmeras ESP32-CAM enviam imagens de gôndolas por HTTP; a API detecta os produtos com
**Ultralytics YOLO11**, aplica a regra de **ruptura de gôndola** e registra os eventos (início, fim, duração, corredor,
funcionário responsável e fluxo de clientes) para análise gerencial.

O YOLO apenas **detecta**. Quem decide se há ruptura é uma regra determinística separada (TCC 2.7 e 4.2).

> **Legenda de verificação usada neste documento**
> ✅ executado e aprovado no ambiente de desenvolvimento · ⚠️ implementado, **não executado** (dependência ou recurso
> indisponível lá) · 👤 depende de você (dados, treino, servidor).
> O ambiente de verificação tinha Python 3.13 com numpy, OpenCV, pandas, pydantic e PyYAML, **sem acesso ao PyPI**:
> fastapi, sqlalchemy, ultralytics, torch e pytest não puderam ser instalados. Veja a seção 12.

## 2. Principais funcionalidades

- `POST /analyze`: recebe JPEG/PNG, detecta produtos, devolve o JSON do contrato do TCC e grava imagem original e anotada.
- Regra de ruptura por câmera/gôndola: mínimo de **60% da capacidade** por produto; evento confirmado após capturas
  consecutivas; início, fim e duração registrados.
- Responsável pela reposição por cruzamento do horário com a escala de funcionários (sem reconhecimento facial).
- Fluxo de clientes: pessoas visíveis por captura (modelo COCO), classificado em baixo/médio/alto.
- Várias câmeras, cada uma apontada para uma gôndola (`camera_id`).
- Consulta (`/ruptures`) e exportação CSV (`/ruptures/export.csv`) com as colunas do TCC 2.5-b.
- Cadastro da escala por API (`/shifts`).
- Scripts de treino, avaliação e validação de dataset; experimentos offline de análise visual (`pattern_masks/`).
- Docker (CPU e GPU).

## 3. Arquitetura

Camadas com *Ports and Adapters* enxuto: o domínio não conhece FastAPI, Ultralytics nem SQL. Isso permite trocar
`yolo11n.pt` por `best.pt` só por configuração e testar a regra de ruptura sem modelo.

```
SDP/
├── main.py                     # uvicorn main:app
├── app/
│   ├── config.py               # Settings (variáveis SDP_*)
│   ├── container.py            # composição das dependências
│   ├── domain/                 # puro: Detection, ShelfProfile/ShelfState, RuptureEvent, Shift, FlowThresholds, ports
│   ├── application/            # AnalyzeImage, TrackRupture, RuptureReport
│   ├── infrastructure/         # YoloDetector, OpenCvCodec, FileImageStore, SQLite (SQLAlchemy), YAML, CSV (Pandas)
│   └── api/                    # rotas, schemas, app factory
├── training/                   # train.py, test_model.py, check_dataset.py
├── pattern_masks/              # experimentos offline (grupos visuais, cobertura, vãos); fora da API
├── dataset/                    # images|labels × train|val|test, data.yaml (to_annotate/: capturas a anotar)
├── config/shelves.yaml         # gôndola (corredor, produtos, capacidade) por câmera
├── models/                     # yolo11n.pt (genérico), best.pt (treinado)
├── scripts/  tests/  docs/  esp32-cam/  Dockerfile  docker-compose*.yml
```

Fluxo de `POST /analyze`: valida tipo, tamanho e `camera_id` → decodifica (OpenCV, 3 canais, com limite de resolução)
→ YOLO de produtos → YOLO de pessoas → grava imagens → avalia a gôndola da câmera → atualiza os eventos → responde.
A inferência roda em *threadpool* (não bloqueia o servidor) e o acesso ao modelo é serializado por *lock*.

**Regras de negócio**

| Regra | Origem |
|---|---|
| Possível ruptura quando `detectado < ceil(capacidade × 0,6)` por produto | TCC 2.7 + sua definição ("gôndola com 60% da capacidade") |
| Início = 1ª captura em ruptura; fim = 1ª captura disponível; duração = fim − início | TCC 2.7 |
| Evento **confirmado** só após `SDP_CONFIRMATIONS_REQUIRED` (padrão 2) capturas consecutivas; pendente que se recupera é descartado | TCC 2.7 |
| Responsável = funcionário(s) escalado(s) no corredor no instante do **fim** do evento | TCC 2.4 |
| Fluxo de clientes = **média de pessoas por captura** durante o evento (baixo/médio/alto) | sua definição |
| Produto do perfil que o modelo carregado **não conhece** não é avaliado (evita ruptura falsa com o `yolo11n.pt` genérico) | decisão técnica |
| Um produto não pode aparecer duas vezes no perfil da mesma câmera | validação (seção 10) |

"60% da capacidade" foi implementada como mínimo **por produto** (`capacity` = máximo de unidades visíveis com a gôndola
cheia). Se a intenção for outra, a regra está isolada em `ProductSlot.required_units`.

**Exceções ao Object Calisthenics** (idiomaticidade Python): `dataclass` com atributos públicos para *value objects* e
modelos Pydantic; `if` sequenciais curtos onde *early return* é mais legível.

## 4. Tecnologias utilizadas

Python 3.11 · FastAPI + Uvicorn · Ultralytics YOLO11 (PyTorch) · OpenCV · NumPy · Pandas (exportação CSV) ·
SQLAlchemy 2 + SQLite · Pydantic / pydantic-settings · PyYAML · Docker / Docker Compose · pytest/unittest.

## 5. Pré-requisitos

- **Python 3.11** (alvo do projeto e da imagem Docker). A suíte foi executada em Python 3.13 ✅.
- ~2 GB de disco (PyTorch). GPU NVIDIA é opcional.
- Docker + Docker Compose (opcional); NVIDIA Container Toolkit para GPU.
- ESP32-CAM AI-Thinker com `esp32-cam/conf-cam.ino`.

## 6. Instalação ⚠️

```bash
python3.11 -m venv .venv
source .venv/bin/activate              # Windows: .venv\Scripts\activate
pip install -r requirements-dev.txt
cp .env.example .env                   # Windows: copy .env.example .env
python scripts/download_weights.py     # baixa o yolo11n.pt (COCO) para models/; exige internet
```

Sem GPU, instale antes o PyTorch para CPU: `pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu`.
As versões em `requirements.txt` são limites inferiores; depois de instalar, registre as que funcionaram com
`pip freeze > requirements.lock`.

## 7. Configuração

Tudo por variáveis de ambiente (prefixo `SDP_`) ou `.env`; veja `.env.example`, comentado. Não há segredos nesta versão.

| Variável | Padrão | Função |
|---|---|---|
| `SDP_MODEL_PATH` | `models/yolo11n.pt` | Pesos dos produtos. **Use `models/best.pt` após o treino** |
| `SDP_CONFIDENCE` | `0.25` | Limiar de confiança (reavalie com o modelo treinado) |
| `SDP_IMGSZ` | `640` | Tamanho de inferência |
| `SDP_DEVICE` | automático | `cpu`, `0`, `cuda:0` |
| `SDP_MIN_OCCUPANCY` | `0.6` | Fração mínima da capacidade |
| `SDP_CONFIRMATIONS_REQUIRED` | `2` | Capturas consecutivas para confirmar a ruptura |
| `SDP_PEOPLE_COUNTING_ENABLED` / `SDP_PERSON_MODEL_PATH` | `true` / `models/yolo11n.pt` | Contagem de pessoas (modelo COCO, classe 0) |
| `SDP_FLOW_LOW_MAX` / `SDP_FLOW_MEDIUM_MAX` | `1.0` / `3.0` | Limites do fluxo — **provisórios, calibre com dados reais** |
| `SDP_DEFAULT_CAMERA_ID` | `cam-01` | Câmera assumida quando a requisição não traz `camera_id` |
| `SDP_MAX_UPLOAD_MB` | `5` | Limite de tamanho do arquivo |
| `SDP_TIMEZONE` | `America/Sao_Paulo` | Fuso dos horários dos eventos e da escala |
| `SDP_DATABASE_URL` | SQLite em `data/sdp.db` | Banco (qualquer URL SQLAlchemy) |

- **Gôndolas por câmera:** `config/shelves.yaml` (corredor, produtos, categoria, capacidade). Os `class_name` devem ser
  **idênticos** aos de `dataset/data.yaml`. Os valores que acompanham o arquivo são exemplos provisórios 👤.
- **Escala de funcionários:** cadastrada pela API (`POST /shifts`).
- **Banco:** SQLite criado na primeira execução (`create_all`, sem migrações). Tabelas desconhecidas já presentes no
  arquivo (por exemplo `captures`) são preservadas.

## 8. Execução

```bash
uvicorn main:app --host 0.0.0.0 --port 5000        # ⚠️ não executado no ambiente de verificação
```

Documentação interativa (OpenAPI): `http://localhost:5000/docs`. Use **um único worker** (padrão): a serialização por
câmera da regra de ruptura é por processo. Sem os pesos, a API sobe, `GET /` informa `model.loaded=false` e
`POST /analyze` responde **503**; não há *fallback* silencioso.

### 8.1 API

| Método | Rota | Descrição |
|---|---|---|
| GET | `/` | Health check: estado dos modelos e câmeras configuradas |
| POST | `/analyze?camera_id=cam-01` | `multipart/form-data`, campo `file` (`image/jpeg` ou `image/png`) |
| GET | `/ruptures` | Eventos confirmados (`camera_id`, `only_open`, `include_pending`, `limit`) |
| GET | `/ruptures/export.csv` | Os mesmos eventos em CSV (colunas do TCC 2.5-b) |
| POST / GET / DELETE | `/shifts`, `/shifts/{id}` | Escala de funcionários |

Respostas de `/analyze`: **200** (contrato do TCC + campos aditivos), **400** (tipo não suportado, arquivo vazio, imagem
não decodificável ou acima do limite de resolução, `camera_id` inválido; sempre com `detail`), **413** (acima do limite
de tamanho) e **503** (modelo indisponível).

```bash
curl -X POST "http://localhost:5000/analyze?camera_id=cam-01" -F "file=@teste.jpeg;type=image/jpeg"
```

Formato da resposta 200 (ilustrativo: a estrutura é a implementada, os valores dependem do modelo e da imagem):

```json
{
  "status": "ok", "filename": "teste.jpeg", "detections_count": 1, "camera_id": "cam-01", "people_count": 2,
  "detections": [{"class_id": 0, "class_name": "produto_1", "confidence": 0.8731,
                  "bbox": {"x1": 102.4, "y1": 55.0, "x2": 180.9, "y2": 210.3}}],
  "shelf": {"aisle": "C10", "min_occupancy": 0.6, "unmonitored_classes": [],
            "products": [{"class_name": "produto_1", "category": "Categoria A", "detected": 1, "required": 6,
                          "state": "possivel_ruptura", "rupture_id": 12, "rupture_confirmed": false}]}
}
```

`shelf` é `null` sem perfil da câmera em `config/shelves.yaml`; `people_count` é `null` se o modelo de pessoas não
estiver disponível. Escala (exemplo): `POST /shifts` com
`{"employee":"Ana","aisle":"C10","starts_at":"2026-06-10T07:00:00","ends_at":"2026-06-10T15:00:00"}`.

Imagens: cada captura é guardada com nome único em `received/<camera>/` e `results/<camera>/`, mais `ultima_imagem.*` e
`ultima_deteccao.jpg`. **Não há rotação automática**: apague imagens antigas conforme sua política de retenção (podem
conter dados de trabalhadores; LGPD, Lei 13.709/2018).

### 8.2 Docker ⚠️

```bash
docker compose up --build                                                  # CPU
docker compose -f docker-compose.yml -f docker-compose.gpu.yml up --build  # GPU (SDP_DEVICE=0 no .env)
```

`models/`, `config/`, `data/`, `received/` e `results/` são volumes. **Os pesos não entram na imagem**: coloque-os em
`models/` no host. Porta 5000, imagem `python:3.11-slim`, PyTorch CPU por padrão (`TORCH_INDEX_URL` para GPU).
Contexto de build estimado a partir das regras do `.dockerignore`: 0,08 MB (era 11,97 MB); o build real não foi executado.

### 8.3 Firmware (ESP32-CAM)

O firmware (`esp32-cam/conf-cam.ino`) envia `multipart/form-data` com o campo `file` (`image/jpeg`) por HTTP e traz
`apiHost`, `apiPort` e `apiPath` no topo, com SSID, senha e IP como marcadores a preencher. Para várias câmeras, grave em
cada uma um `camera_id` diferente no caminho.

> **Atenção:** o `apiPath` do firmware recebido é `/captures?camera_id=cam-01`, e **esta API não tem a rota
> `/captures`** (as rotas disponíveis estão em 8.1). Para a ESP32 alimentar a regra de ruptura, use
> `/analyze?camera_id=cam-01`. Veja a seção 12.

### 8.4 Treinamento do YOLO11 ⚠️👤

O TCC especifica fine-tuning de `yolo11n.pt`, imagem 640 px, ~100 épocas, saída `best.pt`.

1. **Classes:** edite `names` em `dataset/data.yaml` (hoje `produto_1..3`, provisórios) e use os mesmos nomes em
   `config/shelves.yaml`.
2. **Imagens:** capture com a própria ESP32-CAM, na posição e iluminação do experimento, variando ocupação, luz e ângulo.
3. **Anotação:** exporte em **YOLO Detection** (CVAT, Label Studio, Roboflow, LabelImg): um `.txt` por imagem, uma linha
   por objeto `classe x_centro y_centro largura altura`, normalizados de 0 a 1. Imagem sem objetos tem `.txt` vazio.
   Inclua gôndolas vazias/parciais para o modelo reconhecer a *falta* de produto.
4. **Organização:** `dataset/images/{train,val,test}` e `dataset/labels/{train,val,test}` com nomes-base iguais.
5. **Validação:** `python training/check_dataset.py` (✅ a lógica é testada; confere pares, formato, intervalo e classes).
6. **Treino:**
   ```bash
   python training/train.py --device 0 --batch 16      # GPU
   python training/train.py --device cpu --batch 8     # CPU (lento)
   python training/train.py --install                  # copia o best.pt para models/best.pt
   ```
   Hiperparâmetros: `--epochs 100 --imgsz 640 --patience 30 --seed 0 --workers 4`. Saída em `runs/train/sdp/`.
   (O treino de teste recebido foi feito em Windows com `workers: 0`.)
7. **Avaliação:** `python training/test_model.py --weights models/best.pt --split test` (precisão, recall, mAP@0.5,
   mAP@0.5:0.95) grava `runs/eval/metrics_test.json`.
8. **Integração:** `SDP_MODEL_PATH=models/best.pt` no `.env` e reinicie.

*Como ler:* precisão = das detecções, quantas estavam certas; recall = dos produtos reais, quantos foram achados (recall
baixo vira falsa ruptura); mAP@0.5:0.95 é o mais exigente. Após treinar, **reavalie `SDP_CONFIDENCE`**.

Existe um treino de teste em `runs/train/teste_inicial/` (10 épocas, `models/best.pt` é cópia dele). Os resultados desse
treino estão em `runs/train/teste_inicial/results.csv`; **não** foram reavaliados nem validados nesta revisão.

### 8.5 Experimentos de análise visual (`pattern_masks/`) ⚠️

Scripts **offline e experimentais**, independentes da API, sobre fotos de `testes_reais/` e com o modelo de
`runs/train/teste_inicial/weights/best.pt`. Constantes e limiares ficam no topo de cada script. Usam a GPU 0 por padrão;
sem GPU, defina `SDP_DEVICE=cpu`.

```bash
python pattern_masks/shelf_analysis.py      # faixas das prateleiras
python pattern_masks/occupancy_analysis.py  # cobertura e vãos por prateleira
python pattern_masks/generate.py            # grupos por cor (HSV) e máscaras
python pattern_masks/detect_gaps.py         # vãos entre embalagens do mesmo grupo
```

Os candidatos são indícios espaciais e **não comprovam ruptura**; a regra oficial é a da API. As funções puras e o
`main` de `occupancy_analysis.py` (com a inferência substituída) são testados ✅; a execução com o YOLO real não.

## 9. Testes

```bash
python -m unittest discover -s tests -t . -v     # ✅ usado na verificação; não exige pytest
pytest                                           # ⚠️ equivalente, não executado (pytest indisponível lá)
```

Resultado na última execução (Python 3.13): **130 testes, 111 aprovados, 19 pulados, 0 falhas**.

| Arquivo | Valida | Testes | Precisa de |
|---|---|---|---|
| `test_domain.py` | mínimo de 60%, produtos repetidos, fluxo, ciclo do evento, escala | 20 | nada |
| `test_track_rupture.py` | início, confirmação, descarte, fim, responsável | 9 | nada |
| `test_analyze_image.py` | validações 400, imagem bomba, modelo ausente, gravação, regra de ruptura, pessoas | 19 | numpy, opencv |
| `test_opencv_codec.py` | leitura de dimensões JPEG/PNG, limite de resolução, formatos não aceitos | 11 | numpy, opencv |
| `test_report_and_config.py` | relatório, CSV (inclusive injeção de fórmula), YAML, modelo sem pesos | 16 | pandas, pyyaml |
| `test_yolo_detector.py` | adaptador YoloDetector com `ultralytics` **substituta** (carga, filtro de classes, mensagens de erro) | 7 | nada |
| `test_download_weights.py` | `download_weights.py` com `ultralytics` substituta | 4 | nada |
| `test_file_store.py` | gravação concorrente sem colisão, bytes da imagem anotada | 2 | numpy, opencv |
| `test_pattern_masks.py` | geometria, vãos, alocação por prateleira, agrupamento e `main` de `occupancy_analysis` | 16 | numpy, opencv |
| `test_check_dataset.py` | validador de dataset | 7 | pyyaml |
| `test_sql_repositories.py` | persistência SQLite real, argumentos do driver | 7 ⏭ | sqlalchemy |
| `test_api.py` | endpoints, 503 sem pesos, contrato 200/400, escala, CSV | 9 ⏭ | fastapi, httpx, sqlalchemy |
| `test_yolo_integration.py` | adaptador com YOLO11 real | 3 ⏭ | ultralytics + `models/yolo11n.pt` |

⏭ = pulado por dependência ausente no ambiente de verificação. Nenhum teste exige o `best.pt`. Os testes que usam
`ultralytics` substituta validam a lógica do adaptador, **não** o YOLO real.

## 10. Alterações realizadas

Revisão e refatoração sobre o projeto recebido (`SDP_melhor.zip`). Contratos, endpoints, esquema do banco e regras de
negócio foram preservados; um instantâneo de comportamento (avaliação de gôndola, ciclo de ruptura, relatório, CSV,
decodificação, anotação e saída completa de `occupancy_analysis.main`) ficou **idêntico** antes e depois.

**Segurança e robustez**
- **Imagem "bomba" bloqueada:** `OpenCvCodec.decode` lê largura e altura do cabeçalho PNG/JPEG e recusa acima de
  25 megapixels **antes** de decodificar (a ESP32-CAM entrega no máximo 1,9 MP). Antes, um arquivo de poucos KB declarando
  dezenas de milhares de pixels por lado dentro do limite de 5 MB faria o OpenCV alocar gigabytes. Validado com as 96
  imagens reais do projeto (nenhuma recusada; pixels idênticos aos da decodificação direta).
- **Injeção de fórmula no CSV:** células de texto iniciadas por `= + - @` (tab/CR) são prefixadas com `'` na exportação.
  `POST /shifts` aceita nomes sem autenticação, o que permitiria plantar fórmulas abertas depois no Excel.
- **Vazamento de caminho interno:** `GET /` não devolve mais o caminho absoluto dos pesos nem o texto de exceções; mostra
  só o nome do arquivo. O caminho completo e o traceback seguem nos logs.
- **Perfil com produto repetido:** passa a ser rejeitado (`ConfigurationError` ao carregar o YAML). Antes, a mesma captura
  era contada duas vezes e confirmava a ruptura antes do número configurado de capturas.
- Formatos que não sejam JPEG/PNG (por exemplo BMP enviado como `image/jpeg`) passam a retornar 400, como o contrato já
  declarava.

**Qualidade e organização**
- `occupancy_analysis.main` (51 linhas) dividido em `measure_shelf`, `draw_shelf` e `shelf_report`, com a mesma saída.
- `scripts/download_weights.py` não deixa mais uma cópia solta do `yolo11n.pt` na pasta de execução.
- Removidos: `data/app/` (4 cópias byte a byte dos arquivos de `app/`, nunca importadas), `yolo11n.pt` da raiz (hash
  idêntico ao de `models/yolo11n.pt`) e o marcador `requires_weights` do `pytest.ini` (sem uso).
- `.dockerignore`: `__pycache__` e `*.pyc` só valiam na raiz do contexto; agora usam `**/`. Pesos de `models/` deixaram de
  ser embutidos na imagem (já são volume no compose), além de `pattern_masks/`, `esp32-cam/`, `docs/`, `dataset/to_annotate/`
  e `*.md`. Contexto de build medido: **11,97 MB → 0,08 MB** (estimativa por script que aplica as regras do `.dockerignore`; não foi medido com o Docker).
- `.gitignore`: ignora pesos soltos na raiz e em `weights/`.

**Testes:** de 95 (76 aprovados + 19 pulados) para 130 (111 + 19). Os novos falham no código anterior e passam no atual.
O `YoloDetector` e o `download_weights.py`, antes sem nenhum teste executado, passaram a ter cobertura da lógica.

Não alterados de propósito: `app/api/routes.py`, `sql_repositories.py`, `Dockerfile`, compose, `requirements*.txt`,
firmware e `pattern_masks/` (exceto a divisão do `main`). O que depende de fastapi/sqlalchemy/ultralytics reais não pôde
ser executado aqui, então não foi tocado.

## 11. Compatibilidade

- **Dependências:** nenhuma adicionada, removida ou atualizada.
- **API:** rotas, parâmetros e formato de resposta inalterados. Mudam apenas o texto de `detail` do 400 de decodificação
  e o campo `model.error` de `GET /` (sem caminho completo).
- **Comportamento novo:** imagens acima de 25 MP e arquivos que não sejam JPEG/PNG recebem 400. O limite está em
  `MAX_PIXELS` (`app/infrastructure/opencv_codec.py`) e é argumento de `OpenCvCodec(max_pixels=...)`.
- **Banco:** esquema inalterado; a tabela `captures` do `data/sdp.db` recebido é preservada.
- **Docker:** a imagem não contém mais os pesos. Quem usava `docker run` sem volume precisa montar `./models`.

## 12. Limitações conhecidas

- **Rota `/captures` ausente.** O firmware recebido envia para `/captures?camera_id=cam-01`, mas esta API só tem
  `/analyze`. Além disso, o `data/sdp.db` recebido tem uma tabela `captures` (127 linhas: `camera_id`, `received_at_utc`,
  `filename`, `stored_path`, `content_type`, `bytes_count`, `sha256`, `processing_status`) e há pastas `received/` por data
  e `dataset/to_annotate/` com `manifest.csv`, que nenhum código do projeto recebido produz ou lê. Tudo indica que existiu
  um endpoint de coleta de imagens que **não veio no zip**. Nada foi inventado nem apagado: os dados foram preservados.
- **Zip incompleto.** Vieram apenas 4 arquivos de `app/` (faltavam `domain/`, `application/`, `config.py`, `container.py`
  etc.); o restante foi reconstruído a partir da versão anterior do projeto. Confira se não havia alterações suas fora dos
  arquivos recebidos.
- `testes_reais/` (usada por `pattern_masks/`) não veio no zip: esses scripts falham com "Imagem nao encontrada" até a
  pasta existir.
- `weights/yolo26n.pt` não é usado por nada e não é YOLO11; foi mantido. Avalie se deve sair.
- **Não executados** por indisponibilidade do PyPI: servidor FastAPI e testes de API, SQLAlchemy real, YOLO real,
  `train.py`, `test_model.py`, `pytest`, build do Docker e o `uvicorn`. Rode `pytest` na sua máquina para ver os 19 testes
  hoje pulados.
- Sem autenticação nem HTTPS: restrinja a porta 5000 por IP de origem se o servidor estiver na internet. O limite de tamanho é aplicado
  ao ler o arquivo, depois de o framework receber o upload (comportamento do Starlette não verificado aqui); se o
  servidor ficar exposto, configure também um limite de corpo no proxy reverso.
- O intervalo de captura do firmware é 60 s (`INTERVALO_MS`); com 2 confirmações, uma ruptura leva ao menos 1 minuto para
  ser confirmada.
- Fluxo de clientes: média de pessoas visíveis por captura (não é possível identificar a mesma pessoa entre capturas);
  limites provisórios. Persistência com `create_all`, sem migrações. Sem rotação de imagens.
- `models/best.pt` é o modelo do treino de teste (10 épocas); nenhuma métrica foi reavaliada nesta revisão.

**Problemas comuns**

| Sintoma | Causa provável / solução |
|---|---|
| `POST /analyze` retorna 503 | Pesos ausentes: veja `GET /` (`model.error`), `SDP_MODEL_PATH` e `scripts/download_weights.py` |
| 400 "Não foi possível decodificar" | Envie JPEG/PNG válido e com no máximo 25 MP |
| `shelf: null` | `camera_id` sem entrada em `config/shelves.yaml` |
| `unmonitored_classes` preenchido | O modelo carregado não tem essas classes (ex.: `yolo11n.pt` com produtos reais) |
| ESP32 recebe 404 | `apiPath` do firmware não é `/analyze` (veja 8.3) |
| ESP32 não conecta | IP do servidor, porta 5000 no firewall, `--host 0.0.0.0` |
| Inferência lenta | GPU (`SDP_DEVICE=0`) ou reduza `SDP_IMGSZ` |
| Erro de `libGL` em contêiner | Já instalado na imagem; em outras bases instale `libgl1 libglib2.0-0` |

Rastreabilidade requisito → código → teste: [`docs/RASTREABILIDADE.md`](docs/RASTREABILIDADE.md).
