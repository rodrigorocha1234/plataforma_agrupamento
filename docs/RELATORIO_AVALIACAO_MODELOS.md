# Relatório de Avaliação Comparativa — Etapa 06 (P04 V1.5)

- **Origem dos dados:** YouTube Data API v3 (`source=youtube_api`, `run_id=youtube_api_v1`, 16 canais PT-BR de tecnologia, 520 vídeos de treino avaliados).
- **Espaço de comparação comum declarado:** `StandardScaler(SimpleImputer(median)(log_views, engagement_rate))`.
- **Tratamento de ruído declarado:** `excluidos_das_metricas_internas_e_reportados_separadamente` (pontos `-1` do DBSCAN contabilizados em `qtd_ruido` / `proporcao_ruido`).
- **Artefatos Gold no RustFS:**
  - `gold/youtube/engagement/model_evaluation/source=youtube_api/run_id=youtube_api_v1/part-00001.parquet`
  - `gold/youtube/engagement/model_comparison/source=youtube_api/run_id=youtube_api_v1/part-00001.parquet`
  - `gold/youtube/engagement/cluster_profiles/source=youtube_api/run_id=youtube_api_v1/part-00001.parquet`
  - `gold/youtube/engagement/dimensionality_reduction/source=youtube_api/run_id=youtube_api_v1/part-00001.parquet` (`finalidade=visualizacao`, `variancia_explicada_total = 1,0000`)

---

## 1. Tabela Comparativa no Mesmo Espaço de Atributos

| Experimento | Algoritmo | Escalonador | Clusters | Ruído | Silhouette (↑) | Davies-Bouldin (↓) | Calinski-Harabasz (↑) | ARI Médio (↑) | ARI Desvio (↓) | Custo 5×ARI (ms) |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `dbscan_padrao` | `dbscan` | `StandardScaler` | 2 | 5 (0,96%) | `0,4536` | `0,4488` | `34,25` | `0,9473` | `0,0712` | `29,55` |
| `kmeans_k3` | `kmeans` | `StandardScaler` | 3 | 0 (0,00%) | `0,4336` | `0,7905` | `463,65` | `0,9485` | `0,0271` | `185,41` |
| `kmeans_padrao` | `kmeans` | `StandardScaler` | 4 | 0 (0,00%) | `0,4182` | `0,7845` | `434,62` | **`0,9883`** | `0,0123` | `156,42` |
| `kmeans_RobustScaler` | `kmeans` | `RobustScaler` | 4 | 0 (0,00%) | `0,4159` | `0,8128` | `429,84` | `0,9194` | `0,0150` | `174,55` |
| `kmeans_MinMaxScaler` | `kmeans` | `MinMaxScaler` | 4 | 0 (0,00%) | `0,4158` | `0,7987` | `430,05` | `0,9356` | `0,0176` | `164,39` |
| `hierarchical_padrao` | `hierarchical` | `StandardScaler` | 4 | 0 (0,00%) | `0,3944` | `0,8056` | `373,84` | `0,7150` | `0,0813` | `128,97` |
| `kmeans_k5` | `kmeans` | `StandardScaler` | 5 | 0 (0,00%) | `0,3868` | `0,8579` | `442,07` | `0,9757` | `0,0100` | `220,82` |
| `kmeans_sem_escalonamento` | `kmeans` | `sem_escalonamento` | 4 | 0 (0,00%) | `0,1770` | `1,9569` | `144,27` | `0,3658` | `0,0068` | `178,20` |
| `dbscan_eps035` | `dbscan` | `StandardScaler` | 4 | 20 (3,85%) | `0,1477` | `0,5530` | `23,28` | `0,9414` | `0,0363` | `29,36` |

### Achado Crítico sobre Escala (Validação da Hipótese H1)
Ao comparar todos os modelos no **mesmo espaço padronizado**, o baseline `kmeans_sem_escalonamento` cai drasticamente para Silhouette **`0,1770`**, Davies-Bouldin **`1,9569`** e estabilidade ARI **`0,3658`**, confirmando que o escalonamento é indispensável para equilibrar alcance (`log_views`) e engajamento (`engagement_rate`).

---

## 2. Método do Cotovelo (K-Means, $k = 2 \dots 8$)

| $k$ | Inércia (WCSS) | Silhouette (↑) | Davies-Bouldin (↓) | Tempo (ms) |
|---:|---:|---:|---:|---:|
| 2 | `663,10` | `0,3762` | `1,1574` | `29,41` |
| 3 | `372,29` | **`0,4336`** | `0,7905` | `99,85` |
| 4 | `294,88` | `0,4182` | **`0,7845`** | `112,42` |
| 5 | `234,58` | `0,3868` | `0,8579` | `111,43` |
| 6 | `191,47` | `0,3657` | `0,7908` | `100,30` |
| 7 | `165,55` | `0,3699` | `0,8034` | `103,22` |
| 8 | `144,74` | `0,3656` | `0,8078` | `115,72` |

O ponto de inflexão ("cotovelo") ocorre claramente em **$k \in \{3, 4\}$**, onde a queda marginal de inércia desacelera e Silhouette/Davies-Bouldin atingem seus melhores valores (`k=3` melhor Silhouette `0,4336`; `k=4` melhor Davies-Bouldin `0,7845` e maior estabilidade ARI `0,9883`).

---

## 3. Interpretação Qualitativa dos Clusters Reais (`kmeans_padrao`, $k=4$)

| Cluster ID | Vídeos | Participação | Mediana Views | Mediana Engajamento | Perfil Qualitativo |
|---:|---:|---:|---:|---:|---|
| `0` | 241 | 46,35% | `4.335` | `3,55%` | **Baixo Alcance e Baixo Engajamento** |
| `1` | 65 | 12,50% | `219.281` | `8,41%` | **Alto Alcance e Alto Engajamento** |
| `2` | 75 | 14,42% | `4.368` | `10,63%` | **Nicho (Menor Alcance e Alto Engajamento)** |
| `3` | 139 | 26,73% | `116.723` | `3,01%` | **Alto Alcance e Engajamento Moderado/Baixo** |

Os quatro arquétipos previstos na Hipótese H2 emergiram de forma limpa e interpretável a partir dos vídeos reais de canais brasileiros de tecnologia. A decisão formal de seleção do modelo campeão, ADR e registro no Model Registry será realizada na **Etapa 07**.

