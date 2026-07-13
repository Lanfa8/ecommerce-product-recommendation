# Sistema de Recomendação de Produtos — RetailRocket

Recomendação de produtos para e-commerce baseada no **comportamento de
navegação** dos usuários, usando o dataset [RetailRocket](https://www.kaggle.com/datasets/retailrocket/ecommerce-dataset).
O modelo central é uma rede neural de **Neural Collaborative Filtering (NCF)**
em PyTorch, comparada a *baselines* clássicos do scikit-learn.

## Visão geral

- **Modelo central:** NCF — *embeddings* de visitante e item → MLP → sigmoide,
  estimando a probabilidade de interação e gerando recomendações top-N.
- **Baselines:** popularidade, filtragem colaborativa item-item (cosseno) e
  regressão logística.
- **Feedback implícito:** eventos `view`/`addtocart`/`transaction` como
  positivos, com amostragem de negativos (4:1) e filtro de esparsidade.
- **Engenharia de software:** Poetry + lock, Pydantic Settings, ruff +
  pre-commit, padrões de projeto (Factory, Strategy, Template Method),
  DVC (pipeline reprodutível), MLflow (*tracking* + Model Registry) e Docker.

## Requisitos

- Python **3.11+**
- [Poetry](https://python-poetry.org/) (gerência de dependências)
- Docker + Docker Compose (para o servidor MLflow)
- Dados do RetailRocket em `data/` (`events.csv`, `item_properties_part*.csv`,
  `category_tree.csv`)

## Setup

```bash
# 1. Instalar dependências (cria o ambiente virtual)
poetry install

# 2. Configurar variáveis de ambiente a partir do exemplo
cp .env.example .env
# edite .env se necessário (diretórios, URI do MLflow, seed, etc.)

# 3. Validar o ambiente (versão do Python e pacotes obrigatórios)
poetry run python scripts/validate_env.py
```

### Variáveis de ambiente (`.env`)

Prefixo `RECSYS_` (carregadas via Pydantic Settings):

| Variável                     | Padrão                   | Descrição                              |
|------------------------------|--------------------------|----------------------------------------|
| `RECSYS_DATA_DIR`            | `./data`                 | Diretório dos dados                    |
| `RECSYS_MODELS_DIR`          | `./models`               | Diretório dos modelos treinados        |
| `RECSYS_MLFLOW_TRACKING_URI` | `http://localhost:5000`  | URI do *tracking* MLflow               |
| `RECSYS_SEED`                | `42`                     | Seed global (reprodutibilidade)        |
| `RECSYS_MIN_INTERACTIONS`    | `5`                      | Mínimo de interações no filtro esparso |
| `RECSYS_NEGATIVE_RATIO`      | `4`                      | Razão de negativos por positivo        |

## Reproduzir a pipeline (DVC)

A pipeline tem quatro estágios versionados
(`preprocess → feature_eng → train → evaluate`):

```bash
# Sobe o servidor MLflow (necessário para o estágio de treino registrar runs)
docker compose up -d mlflow

# Executa toda a pipeline de forma reprodutível
poetry run dvc repro
```

Saídas: `data/processed/`, `data/features/`, `models/ncf.pt` e `metrics.json`
(métricas de teste). Parâmetros em `params.yaml` e `configs/experiment.yaml`.

> Observação: o estágio `train` registra parâmetros, métricas e o artefato do
> modelo no MLflow. Sem o servidor no ar (ou uma `RECSYS_MLFLOW_TRACKING_URI`
> apontando para um *store* local `file:`), o estágio falha ao conectar.

## MLflow — tracking e Model Registry

```bash
# Interface web em http://localhost:5000
docker compose up mlflow

# Após >= 3 runs registradas, registrar o melhor modelo e promover a Production
poetry run python scripts/register_model.py
```

O `register_model.py` seleciona o *run* de maior `roc_auc`, registra o modelo
como `retailrocket-ncf` e o promove `Staging → Production` no Model Registry.

## Treino e inferência

```bash
# Treino avulso (fora do DVC), lendo configs/experiment.yaml
poetry run python scripts/train.py

# Avaliação no split de teste, gera metrics.json
poetry run python scripts/evaluate.py
```

Para servir recomendações, use o *seam* de inferência
(`src/recsys/inference/recommender.py`):

```python
from recsys.inference.recommender import RecommendationService

service = RecommendationService(modelo_treinado)
itens = service.top_n(visitor_id=123, n=10)
```

## Testes e qualidade

```bash
poetry run pytest          # suíte de testes
poetry run ruff check .    # lint (deve passar sem erros)
poetry run pre-commit run --all-files
```

## Docker

```bash
# Servidor MLflow
docker compose up mlflow

# Container de treino (depende do MLflow)
docker compose up train
```

## Estrutura do projeto

```
├── configs/experiment.yaml     # hiperparâmetros do experimento
├── params.yaml                 # parâmetros DVC (filtro, split, amostragem)
├── dvc.yaml / dvc.lock         # pipeline reprodutível (4 estágios)
├── docker-compose.yml          # serviços mlflow + train
├── Dockerfile                  # imagem multi-stage (Poetry → runtime)
├── scripts/                    # estágios e utilitários executáveis
│   ├── validate_env.py         # validação de ambiente
│   ├── preprocess.py           # estágio 1: limpeza + split temporal
│   ├── feature_eng.py          # estágio 2: rótulos + amostragem de negativos
│   ├── train.py                # estágio 3: treino + checkpoint
│   ├── evaluate.py             # estágio 4: métricas de teste
│   └── register_model.py       # promoção no MLflow Model Registry
├── src/recsys/
│   ├── config/                 # settings (Pydantic) + seeds
│   ├── data/                   # loaders + split temporal
│   ├── features/               # engenharia de features + negative sampling
│   ├── preprocessing/          # estratégias de pré-processamento (Strategy)
│   ├── models/                 # base (Template Method), factory, ncf, baselines
│   ├── evaluation/             # métricas de ranqueamento e classificação
│   ├── training/               # trainer + utils MLflow + amostragem
│   └── inference/              # RecommendationService (top-N)
└── tests/                      # espelha src/ (pytest)
```

### Padrões de projeto

- **Factory** — `ModelFactory` cria recomendadores por nome
  (`ncf`, `popularity`, `itemcf`, `logreg`).
- **Template Method** — `BaseRecommender.fit` define o esqueleto de treino
  (`_setup → _train_epoch → _validate → _should_stop`).
- **Strategy** — `Preprocessor` (identidade / *standard scaler*).

## Model Card

Detalhes do modelo, dados, métricas, limitações e considerações éticas em
[`MODEL_CARD.md`](MODEL_CARD.md).
