# ADR-003: Escopo Evolutivo do Ciclo 2 (Features V1.5 `FS04`, `GMM`/`HDBSCAN` e Governança Challenger/Champion)

- **Status:** Aceito (Etapa 01 — Ciclo 2)
- **Data:** 2026-12-01
- **Projeto:** P04 — YouTube Engagement Clustering (V1.5)

---

## 1. Contexto
Com o Ciclo 1 concluído e aprovado (`p04_youtube_engagement_clustering@champion` em produção local via Docker Compose), o Ciclo 2 tem como objetivo evoluir a capacidade analítica de segmentação sem quebrar compatibilidade com os contratos V1.5, a camada Medallion do RustFS ou o MLflow Model Registry.

---

## 2. Decisões Arquiteturais do Ciclo 2
1. **Preservação do `@champion` do Ciclo 1:** a versão atual em produção permanece intacta durante todo o desenvolvimento do Ciclo 2; eventuais promoções só ocorrem na Etapa 07 após comprovação pela função `comparar_challenger_champion()`.
2. **Ativação controlada de `FS04` na Etapa 04:** habilitar `like_rate`, `comment_rate`, `views_per_day` e `views_subscribers_ratio` exclusivamente via `config/atributos.yaml`, mantendo validação AST restrita e paridade Pandas/Polars.
3. **Ampliação de algoritmos na Etapa 05:** adicionar `GaussianMixture` (`sklearn.mixture.GaussianMixture`, suporta `.predict()` e `.predict_proba()`) e `HDBSCAN` (`sklearn.cluster.HDBSCAN`, nativo no `scikit-learn 1.9.1`, transdutivo), mantendo `KMeans`, `DBSCAN` e `AgglomerativeClustering` para comparação direta.
4. **Coleta longitudinal real na Etapa 02:** coletar novo snapshot `youtube_api_c2_v1` sob `source=youtube_api` (mantendo o snapshot `youtube_api_v1` preservado para análise de drift longitudinal na Etapa 09).
5. **Sem código antecipado na Etapa 01:** nenhuma alteração em `src/`, `config/` ou `docker-compose.yaml` é realizada nesta etapa documental.

---

## 3. Consequências
- Permite validar empiricamente o ganho de features de velocidade e decomposição de engajamento em dados reais longitudinais.
- Garante rollback imediato e não destrutivo para o `@champion` do Ciclo 1 caso o `challenger` não atinja a margem mínima de promoção.

