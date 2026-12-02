# Definição do Problema — Ciclo 2 (P04: YouTube Engagement Clustering V1.5)

## 1. Contexto e Baseline do Ciclo 1
O Ciclo 1 validou o pipeline completo ponta a ponta sobre dados reais da YouTube Data API v3 (`source=youtube_api`, `run_id=youtube_api_v1`, 16 canais brasileiros de tecnologia, 650 vídeos regulares válidos), promovendo **`kmeans_padrao`** (`KMeans(k=4)` + `SimpleImputer(median)` + `StandardScaler` sobre `FS03: [log_views, engagement_rate]`) como **`p04_youtube_engagement_clustering@champion`** (pontuação multicritério **`0,8658`**, Silhouette `0,4182`, ARI `0,9883`).

---

## 2. Pergunta Central do Ciclo 2
> **Pergunta central:** A incorporação de atributos de velocidade de alcance (`views_per_day`) e granularidade de engajamento (`like_rate`, `comment_rate`, `views_subscribers_ratio`) configurados exclusivamente via YAML V1.5 (`FS04`), combinada a novos algoritmos probabilísticos/baseados em densidade hierárquica (`GMM` e `HDBSCAN`), produz um modelo *challenger* superior ao `@champion` do Ciclo 1 (`0,8658`) com ganho real de interpretabilidade e estabilidade (`ARI >= 0,70`)?

---

## 3. Hipóteses do Ciclo 2
- **H5 (Velocidade vs. Volume acumulado):** `views_per_day` (com `clip(lower=1)` em `video_age_days`) distinguirá vídeos recentes de crescimento acelerado de vídeos antigos que acumularam visualizações lentamente, reduzindo o viés temporal de `log_views`.
- **H6 (Decomposição do engajamento):** separar `like_rate` e `comment_rate` revelará perfis de vídeos polêmicos/debate (alto `comment_rate`) versus tutoriais práticos de alta aprovação (alto `like_rate`).
- **H7 (Novas famílias de algoritmos):** `GaussianMixture` (`GMM`) capturará clusters elípticos/covariâncias distintas com probabilidades suaves de pertencimento, enquanto `HDBSCAN` identificará regiões densas de densidades variáveis com menor sensibilidade a `eps` que o `DBSCAN`.
- **H8 (Extensibilidade pura via YAML V1.5):** habilitar `FS04` exigirá apenas alteração em `config/atributos.yaml` e `config/processamento.yaml`, sem modificar o interpretador AST V1.5.

---

## 4. Critérios de Sucesso e Promoção (`Challenger` vs. `Champion`)
1. **Superação formal do `@champion` do Ciclo 1:** o candidato vencedor do Ciclo 2 só substituirá `@champion` se for elegível (`config/selecao.yaml`) **e** superar a pontuação `0,8658` por margem mínima de **`+0,02`** (`>= 0,8858`), conforme `comparar_challenger_champion()`.
2. **Qualidade de engenharia preservada:** Python 3.12+, `mypy --strict` sem erros e sem `Any`, 100% de testes automatizados passando, paridade Pandas/Polars preservada, zero persistência local de datasets/modelos.
3. **Observabilidade ampliada:** manter `p04-app-streamlit`, `mlflow-server`, `storage` (RustFS) e `postgres` saudáveis, preservando a separação estrita de origens (`source=youtube_api`).

