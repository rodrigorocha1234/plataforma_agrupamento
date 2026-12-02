# Histórico de Versões — P04: YouTube Engagement Clustering

| Versão / Artefato | Data | Descrição | Rastreabilidade |
|---|---|---|---|
| **Projeto `0.1.0` (Ciclo 1 completo)** | 2026-12-01 | Implementação das 10 etapas SENAI sob contrato V1.5 (AST restrita com listas encadeáveis e `valor`), motores Pandas/Polars e sklearn, RustFS Medallion, MLflow Registry e Streamlit/Plotly em Docker Compose. | `pyproject.toml`, `docs/estado_projeto.yaml` |
| **Dataset `source=synthetic` (`etapa02..05_sintetico_v1`)** | 2026-12-01 | Lote sintético reproduzível (`seed=42`, 20 canais, 1.000 vídeos únicos) usado para validação inicial de contratos e paridade. | `bronze/silver/gold/.../source=synthetic/` |
| **Dataset `source=youtube_api` (`youtube_api_v1`)** | 2026-12-01 | Coleta real autorizada via YouTube Data API v3 (`16` canais PT-BR de tecnologia, `795` vídeos brutos → `650` válidos, `145` rejeitados: `144` lives, `1` idade negativa). | `bronze/silver/gold/.../source=youtube_api/run_id=youtube_api_v1/` |
| **Modelo Registry `p04_youtube_engagement_clustering` v1** | 2026-12-01 | Primeira promoção oficial do campeão `kmeans_padrao` (Etapa 07, score `0,8658`, ARI `0,9883`). | MLflow Model Registry (`@champion` inicial) |
| **Modelo Registry `p04_youtube_engagement_clustering` v2** | 2026-12-01 | Promoção pós-execução fim a fim via `Main` + `FachadaPipeline` (Etapa 08); rollback não destrutivo `v2 → v1 → v2` validado na Etapa 10. | MLflow Model Registry (`@champion` atual) |

