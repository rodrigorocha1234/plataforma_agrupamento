# ADR-002: Seleção do Modelo Campeão (`kmeans_padrao`) e Promoção no MLflow Model Registry

- **Status:** Aceito (Etapa 07 — Seleção do modelo)
- **Data:** 2026-12-01
- **Projeto:** P04 — YouTube Engagement Clustering (V1.5)

---

## 1. Contexto
Na Etapa 06, nove configurações de clustering (`kmeans`, `dbscan`, `hierarchical`, variando escalonadores e hiperparâmetros) foram avaliadas no mesmo espaço padronizado (`StandardScaler(SimpleImputer(median)(log_views, engagement_rate))`) sobre 520 vídeos reais de treino da YouTube Data API v3 (`youtube_api_v1`).

---

## 2. Critérios de Decisão (`config/selecao.yaml`)
Pesos configuráveis aplicados sobre critérios normalizados em $[0, 1]$:
- **Qualidade geométrica:** `35%` (Silhouette, Davies-Bouldin invertido e Calinski-Harabasz)
- **Interpretabilidade:** `25%` (granularidade de 3–4 perfis e penalidade por ruído)
- **Estabilidade (ARI):** `20%` (`ari_medio - 0.5 * ari_desvio`)
- **Custo computacional:** `10%` (tempo de execução invertido)
- **Utilidade operacional:** `10%` (suporte nativo a `.predict()` vs. transdutivo)

Restrições obrigatórias (sem promoção sem evidências): `n_clusters_validos >= 3`, `proporcao_ruido <= 0,15`, `silhouette >= 0,25` e `ari_medio >= 0,70`. Ordem de desempate: `estabilidade → qualidade → interpretabilidade → custo`.

---

## 3. Decisão
Promover **`kmeans_padrao`** (`KMeans(n_clusters=4, random_state=42, n_init=10)` com `SimpleImputer(median)` + `StandardScaler`) como versão `1` / alias **`@champion`** do modelo **`p04_youtube_engagement_clustering`** no MLflow Model Registry, com pontuação final **`0,8658`**.

### Comparação com Principais Alternativas
- **`kmeans_MinMaxScaler` (2º, `0,8470`) e `kmeans_RobustScaler` (3º, `0,8373`):** desempenho próximo, porém com estabilidade ARI inferior (`0,9356` e `0,9194` vs. `0,9883` do `StandardScaler`).
- **`kmeans_k3` (4º, `0,8292`):** Silhouette ligeiramente superior (`0,4336`), mas funde dois perfis distintos de engajamento e apresenta menor estabilidade (`0,9485`) e maior custo.
- **`hierarchical_padrao` (6º, `0,7313`):** estabilidade substancialmente menor (`ARI = 0,7150`) e natureza transdutiva (sem `.predict()` nativo).
- **`dbscan_padrao` (7º, inelegível):** apesar de Silhouette `0,4536`, colapsou em apenas 2 clusters (abaixo do mínimo de 3), com Calinski-Harabasz baixo (`34,25`) e sem `.predict()` nativo.
- **`kmeans_sem_escalonamento` (9º, inelegível):** falhou nas restrições mínimas no espaço comum (`Silhouette = 0,1770`, `ARI = 0,3658`).

---

## 4. Consequências
- O artefato serializado (`pipeline_modelo.pkl`) no bucket `mlflow-artifacts` mantém o `preprocessador` ajustado no treino acoplado ao `estimador` e à lista de `features`, pronto para consumo na Etapa 08 (Implantação) sem *data leakage*.
- A escolha pode ser reavaliada automaticamente em novos ciclos ajustando apenas `config/selecao.yaml` e reexecutando o pipeline.

