# Relatório Final — Ciclo 1 (P04: YouTube Engagement Clustering V1.5)

## 1. Síntese Executiva
O Ciclo 1 do projeto **P04 — YouTube Engagement Clustering V1.5** concluiu integralmente as **10 etapas da metodologia SENAI**, com aprovações humanas entre todas as etapas, gates Docker Compose executados antes e depois de cada etapa, zero persistência local de datasets/modelos, tipagem `strict` sem `Any` e validação sobre **dados reais da YouTube Data API v3** (`source=youtube_api`, 16 canais brasileiros de tecnologia, 795 vídeos coletados → 650 regulares válidos).

---

## 2. Revisão das Hipóteses (Etapa 01 vs. Evidências Reais)

| Hipótese | Veredito | Evidência Real (`youtube_api_v1`) |
|---|---|---|
| **H1 (Efeito de escala):** padronização + `log_views` melhora a separação frente a `sem_escalonamento`. | **Confirmada** | No espaço padronizado comum, `kmeans_sem_escalonamento` caiu para Silhouette `0,1770`, DB `1,9569` e ARI `0,3658`, contra `0,4182` / `0,7845` / `0,9883` do `kmeans_padrao` (`StandardScaler`). |
| **H2 (Perfis interpretáveis):** vídeos se organizam em 4 perfis claros de alcance e engajamento. | **Confirmada** | Os 4 perfis emergiram naturalmente no `kmeans_padrao` (k=4): Baixo Alcance/Baixo Engajamento (46,35%), Alto Alcance/Baixo Engajamento (26,73%), Nicho Alto Engajamento (14,42%, engajamento mediano 10,63%) e Alto Alcance/Alto Engajamento (12,50%, mediana 219 mil views). |
| **H3 (Comportamento de algoritmos):** K-Means e Hierárquico geram partições completas; DBSCAN isola ruído e é sensível a `eps`. | **Confirmada** | `dbscan_padrao` isolou 5 pontos de ruído mas colapsou em 2 clusters; `dbscan_eps035` elevou ruído para 20 pontos e derrubou Silhouette para `0,1477`; `kmeans_padrao` atingiu a maior estabilidade (`ARI = 0,9883`) com suporte nativo a `.predict()`. |
| **H4 (Equivalência entre motores):** Pandas e Polars preservam paridade numérica/nulos/schema; ML sem fallback silencioso. | **Confirmada (tabular) / Bloqueio documentado (`pycaret`)** | Paridade exata Pandas vs. Polars comprovada nas Etapas 03 e 04 (incluindo 12 itens V1.5 e 3+ expressões encadeáveis com `valor`); `pycaret` não instalado/inativo bloqueia explicitamente sem fallback silencioso. |

---

## 3. Resumo dos Entregáveis por Etapa
1. **Etapa 01:** `DEFINICAO_PROBLEMA.md`, `ADR_001_ESCOPO_E_ESTRATEGIA_DADOS.md`.
2. **Etapa 02:** 6 buckets Medallion no RustFS, contratos YAML estritos, coleta real YouTube Data API v3 (`795` vídeos) e `DICIONARIO_DADOS.md`.
3. **Etapa 03:** Silver Parquet (`650` vídeos integrados, `145` rejeitados: `144` lives + `1` idade negativa) com paridade Pandas/Polars.
4. **Etapa 04:** Interpretador AST restrito V1.5 (sem `eval`/`exec`, variável `valor`), `RELATORIO_EDA_ATRIBUTOS.md`, `FS01`–`FS06` e notebook didático sem outputs locais.
5. **Etapa 05:** Correção do `mlflow-server` (`healthy`), K-Means didático em NumPy isolado, 9 experimentos no MLflow Server e Gold Parquet.
6. **Etapa 06:** Avaliação no mesmo espaço comum, curva do cotovelo, estabilidade ARI, `cluster_profiles`, projeção PCA 2D `visualizacao` e `RELATORIO_AVALIACAO_MODELOS.md`.
7. **Etapa 07:** Seleção multicritério configurável (`config/selecao.yaml`), promoção de `kmeans_padrao` (`0,8658`) no MLflow Model Registry (`@champion`), `MODEL_CARD.md` e `ADR_002_SELECAO_MODELO.md`.
8. **Etapa 08:** `Main` (`aplicacao_principal.py`) + `FachadaPipeline`, inferência `@champion`, painel **Streamlit + Plotly** containerizado (`p04-app-streamlit` `healthy` na porta `8501`) e `GUIA_USO.md`.
9. **Etapa 09:** Monitoramento nos 7 prefixos do bucket `monitoring` (PSI, KS, cluster drift, alinhamento húngaro, alertas) e `RUNBOOK_MONITORAMENTO.md`.
10. **Etapa 10:** Gerenciador de retreinamento/challenger/rollback não destrutivo testado no MLflow Registry, `RUNBOOK_MANUTENCAO.md`, `PLANO_EVOLUCAO.md`, `HISTORICO_VERSOES.md` e este relatório final.

