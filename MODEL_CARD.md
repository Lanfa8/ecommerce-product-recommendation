# Model Card — Recomendador RetailRocket (NCF)

Cartão de modelo do sistema de recomendação de produtos treinado sobre o
dataset **RetailRocket**, baseado no comportamento de navegação dos usuários.

## Detalhes do modelo

- **Nome:** `retailrocket-ncf`
- **Arquitetura:** Neural Collaborative Filtering (NCF). Tabelas de *embedding*
  para `visitor` e `item` concatenadas e alimentadas em um MLP
  (`hidden = [64, 32]`, ativação ReLU) com saída sigmoide estimando
  `P(interação | visitante, item)`.
- **Framework:** PyTorch.
- **Treino:** perda `BCELoss` em *mini-batches* (`batch_size = 1024`), otimizador
  Adam (`lr = 1e-3`), *early stopping* pela AUC de validação
  (`patience = 3`, `max_epochs = 20`).
- **Dimensão dos embeddings:** 32.
- **Seed:** 42 (determinismo em `random`, `numpy` e `torch`).
- **Entrada:** índices contíguos de visitante e item (mapeados a partir dos ids
  brutos pelo *trainer*).
- **Saída:** para um visitante, os `k` itens com maior score previsto (top-N).

## Uso pretendido

- **Caso de uso primário:** gerar recomendações top-N de itens para um visitante
  de e-commerce a partir do histórico implícito de navegação
  (`view`, `addtocart`, `transaction`).
- **Usuários pretendidos:** camada de serviço de recomendação (ver
  `RecommendationService.top_n`, o *seam* limpo que uma futura API FastAPI
  consumiria). Para o modelo NCF, esse *seam* é carregado via
  `load_ncf_service("models/ncf.pt")`, que traduz ids de visitante/item
  brutos para o espaço de índice do checkpoint (e de volta).
- **Fora de escopo:** decisões de alto risco, personalização sensível, ou uso
  com dados de identificação pessoal — as *features* do dataset são anonimizadas.

## Dados de treino

- **Fonte:** [RetailRocket e-commerce dataset](https://www.kaggle.com/datasets/retailrocket/ecommerce-dataset)
  (`events.csv`: ~2,76M eventos, ~1,4M visitantes, ~235k itens).
- **Feedback implícito:** eventos `view`/`addtocart`/`transaction` são tratados
  como positivos (rótulo 1); negativos são amostrados aleatoriamente na razão
  **4:1** (`negative_ratio = 4`).
- **Filtro de esparsidade:** iterativo (ponto-fixo), mantendo apenas
  visitantes/itens com pelo menos **5 interações** (`min_interactions = 5`).
- **Split temporal (anti-vazamento):** ordenação ascendente por `timestamp`,
  com 15% para validação e 15% para teste (`val_frac = test_frac = 0.15`).
- **Pipeline reprodutível:** versionado com DVC
  (`preprocess → feature_eng → train → evaluate`).

## Métricas

Comparação do NCF contra os *baselines* scikit-learn. Métricas de
classificação em validação (com rótulos e negativos amostrados) e métricas de
ranqueamento top-10 sobre uma amostra de visitantes com positivos.

Números de um `dvc repro` completo (`max_epochs: 20`, seed 42), avaliados na
**validação** sobre a mesma população filtrada (ids vistos no treino) para
comparação justa. Ranking com `k = 10`.

| Modelo      | ROC-AUC | PR-AUC | F1     | Recall@10 | NDCG@10 | HitRate@10 |
|-------------|---------|--------|--------|-----------|---------|------------|
| **NCF**     | 0.635   | 0.327  | 0.349  | 0.0019    | 0.0015  | 0.007      |
| Popularity  | 0.699   | 0.404  | 0.000¹ | 0.0071    | 0.0044  | 0.018      |
| LogReg      | 0.500   | 0.200  | 0.000¹ | 0.0003    | 0.0004  | 0.001      |
| Item-CF     | N/A²    | N/A²   | N/A²   | N/A²      | N/A²    | N/A²       |

Métricas de teste do NCF (`metrics.json`, gerado pelo estágio `evaluate` sobre
`data/processed/test.parquet`): **Recall@10 = 0.0020**, **NDCG@10 = 0.0016**,
**HitRate@10 = 0.003**.

¹ Popularity e LogReg não produzem probabilidade calibrada por par; usa-se
`item_popularity` como *proxy* de score. Como esses valores são ≪ 0,5, o
limiar de 0,5 na F1 zera as predições positivas (F1 = 0). A ROC-AUC da
popularidade é ainda favorecida porque o *proxy* coincide com o próprio sinal
de popularidade — interpretar com cautela.

² Item-CF não avaliado no catálogo completo: a matriz densa
visitante × item exigiria ~12,2 GiB (`MemoryError`), confirmando a limitação de
escala do *baseline* (ver Limitações).

**Discussão (honesta):** neste recorte, o *baseline* de popularidade é o mais
forte nas métricas de ranqueamento — resultado comum com feedback implícito
esparso e catálogo grande (~235k itens), onde recomendar itens populares acerta
mais na cauda curta. O NCF aprende sinal real (ROC-AUC 0,635 > 0,5 e a única F1
não nula), superando a regressão logística, mas não supera a popularidade neste
experimento base. Melhorias plausíveis: mais épocas/regularização, *features* de
conteúdo, ponderar `transaction` acima de `view`, e amostragem de negativos
informada por popularidade. Os valores absolutos de ranqueamento são baixos por
serem top-10 sobre ~235k itens.

Métricas implementadas em `src/recsys/evaluation/metrics.py`:
`recall_at_k`, `ndcg_at_k`, `hit_rate_at_k`, `classification_metrics`
(ROC-AUC, PR-AUC, F1).

## Limitações

- **Features anonimizadas/hasheadas:** o dataset expõe apenas ids e
  `categoryid`/`available`; não há sinal semântico de conteúdo do item.
- **Cold-start:** o filtro de esparsidade (≥5 interações) e o mapeamento
  id→índice descartam visitantes/itens não vistos no treino — o modelo não
  recomenda para visitantes/itens novos (a avaliação restringe a população
  conhecida para comparação justa entre modelos).
- **Desbalanceamento view ≫ conversão:** `view` domina em relação a
  `addtocart`/`transaction`; tratar todos como positivos favorece popularidade
  sobre intenção de compra.
- **Escala do Item-CF:** a similaridade item-item usa matriz densa, adequada ao
  *baseline* mas não à escala do catálogo completo.

## Considerações éticas e de viés

- **Viés de popularidade:** tanto o *baseline* de popularidade quanto o NCF
  tendem a reforçar itens já populares, reduzindo diversidade e cauda longa.
- **Feedback loop:** recomendar o que é popular pode ampliar o próprio sinal de
  popularidade ao longo do tempo.
- **Ausência de dados sensíveis:** por serem anonimizados, os dados reduzem o
  risco de exposição individual, mas também impedem auditorias de viés
  demográfico.

## Reprodutibilidade

- Seeds fixas (42), `poetry.lock` versionado, pipeline DVC e *tracking* MLflow
  (parâmetros, métricas e artefato por *run*; ver `scripts/register_model.py`
  para promoção ao estágio *Production* no Model Registry).
- Ver `README.md` para instruções de setup e execução.
