# Runbook de Monitoramento e Resposta a Alertas — P04 (V1.5)

## 1. Escopo e Arquitetura de Monitoramento
Todos os relatórios de monitoramento são gravados no bucket `monitoring` do RustFS, sob os sete prefixos oficiais:
- `monitoring/youtube/data_quality/` — completude, contagem de registros, nulos e infinitos.
- `monitoring/youtube/data_drift/` e `feature_drift/` — PSI (*Population Stability Index*) e teste KS (*Kolmogorov-Smirnov*) comparando o lote atual com a baseline (`training`).
- `monitoring/youtube/cluster_drift/` — PSI categórico de distribuição de clusters e proporção de ruído (`-1`).
- `monitoring/youtube/model_stability/` — ARI e acurácia pós-alinhamento húngaro (`linear_sum_assignment`), invariante à permutação nominal de IDs de cluster.
- `monitoring/youtube/pipeline_metrics/` — latência de inferência em milissegundos (sem prometer métricas supervisionadas inexistentes em clustering).
- `monitoring/youtube/alerts/` — consolidação de alertas (`OK`, `ATENCAO`, `CRITICO`).

Todos os thresholds são configurados em [monitoramento.yaml](file:///home/rodrigo/PycharmProjects/agrupamento/config/monitoramento.yaml).

---

## 2. Matriz de Severidades e Ações de Mitigação

| Alerta / Condição | Threshold YAML | Severidade | Ação Operacional |
|---|---|---|---|
| Ausência ou escassez de dados (`qtd_registros_lote`) | `< 10` | **CRITICO** | Verificar falha na coleta YouTube API / quota diária / conectividade RustFS; bloquear atualização de produção. |
| Nulos excessivos ou infinitos | `> 5%` nulos ou `> 0` inf | **CRITICO** | Inspecionar `silver/youtube/rejected/` e expressões V1.5 em `config/atributos.yaml`. |
| Feature Drift (`psi_*`) | `>= 0,10` (Atenção) / `>= 0,25` (Crítico) | **ATENCAO / CRITICO** | Investigar mudança sazonal ou novos canais; em nível crítico, abrir ciclo de retreinamento (Etapa 10). |
| Cluster Drift (`psi_clusters`) | `>= 0,10` / `>= 0,25` | **ATENCAO / CRITICO** | Revisar `cluster_profiles` atualizados; se perfis perderem separação, retreinar e reavaliar na Etapa 06/07. |
| Ruído excessivo (`proporcao_ruido`) | `> 15%` | **CRITICO** | Recalibrar hiperparâmetros (`eps`/`min_samples` para DBSCAN) ou auditar anomalias na coleta. |
| Estabilidade baixa (`ari_estabilidade`) | `< 0,70` | **CRITICO** | Não promover novo modelo; investigar instabilidade numérica, outliers extremos ou alteração de features. |
| Latência de inferência | `> 500 ms` | **ATENCAO** | Verificar recursos do container `p04-app-streamlit` e tamanho do lote em memória. |

