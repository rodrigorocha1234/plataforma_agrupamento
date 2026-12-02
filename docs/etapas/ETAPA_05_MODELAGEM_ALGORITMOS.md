# Etapa 05 — Modelagem

## Objetivos e implementação
Implementar K-Means NumPy com inicialização, atribuição, atualização, convergência, cluster vazio e seed; comparar sklearn K-Means e DBSCAN; hierárquico como terceiro; MiniBatch, HDBSCAN, GMM opcionais após núcleo. Experimentar scalers, k, eps, min_samples; PCA opcional.

## Entregáveis
Pipelines, runs MLflow, modelos e atribuições Gold.

## Critérios de aceitação
Testes determinísticos, artefatos, configuração YAML; sem escolher vencedor antes da avaliação.

## Checklist obrigatório
- [x] Ler regras Python e estado do projeto.
- [x] Gate Compose inicial e dependências necessárias.
- [x] Explicar conceitos e decisões antes de implementar.
- [x] Implementar somente escopo da etapa.
- [x] Executar testes e type checking aplicáveis; registrar comandos e resultados.
- [x] Gate Compose final, evidências sanitizadas e diff.
- [x] Registrar riscos, pendências e entregáveis reais.
- [x] Solicitar aprovação explícita.

## Evidências de execução (preencher)

- **Data/hora (local):** 2026-12-01 21:18–21:26 (-03:00)
- **Estado ao término:** `AGUARDANDO_APROVACAO`
- **Run ID Modelagem:** `etapa05_sintetico_v1` (sobre `etapa04_sintetico_v1`, 714 treino / 179 validação, `source=synthetic`, motor `pandas` + `sklearn`, `modelo_vencedor_selecionado: false`)

### Correção de Infraestrutura na Etapa 05 (Docker Compose)
- Removida flag `--allowed-hosts "*"` incompatível com `ghcr.io/mlflow/mlflow:v2.16.0` em `docker-compose.yaml`, preservando integralmente volumes e serviços existentes.
- `docker compose --profile servico_ml up -d --no-deps mlflow`: exit 0 — container `mlflow-server` passou para **`Up (healthy)`** na porta `5000`; `curl -fsS http://localhost:5000/health` retornou `OK`.
- `docker exec mlflow-postgres psql -U mlflow -d mlflow -c "SELECT 1;"`: exit 0 (`1`).

### Experimentos Registrados no MLflow Server e Camada Gold (RustFS)
Experimento MLflow: `P04_YouTube_Engagement_Clustering` (9 runs `FINISHED`, zero diretório local `./mlruns`):
- `kmeans_padrao` (`StandardScaler`, k=4): Silhouette `0.6174`, DB `0.5157`, CH `1207.70`, inércia `233.99`
- `dbscan_padrao` (`StandardScaler`, eps=0.5, min_samples=5): 2 clusters, 3 pontos de ruído (`0.42%`), Silhouette `0.5286`, DB `0.8241`
- `hierarchical_padrao` (`StandardScaler`, Ward, k=4): Silhouette `0.6178`, DB `0.5125`, CH `1202.71`
- `kmeans_sem_escalonamento` (baseline): Silhouette `0.5531`, DB `0.4334`, CH `1967.87`
- `kmeans_MinMaxScaler`: Silhouette `0.4560`, DB `0.8571`, CH `2321.55`
- `kmeans_RobustScaler`: Silhouette `0.6227`, DB `0.4822`, CH `1042.06`
- `kmeans_k3`: Silhouette `0.5558`, inércia `432.36` | `kmeans_k5`: Silhouette `0.6321`, inércia `142.17`
- `dbscan_eps035`: 2 clusters, 4 pontos de ruído (`0.56%`), Silhouette `0.5298`

Artefatos persistidos no RustFS:
- `silver/youtube/datasets/{training,validation,reference}/source=synthetic/run_id=etapa05_sintetico_v1/part-00001.parquet`
- `gold/youtube/engagement/clustering/{kmeans,dbscan,hierarchical}/source=synthetic/run_id=etapa05_sintetico_v1/exp=*/part-00001.parquet`
- `gold/youtube/engagement/cluster_centroids/` e `cluster_noise/`
- `mlflow-artifacts/modelos/synthetic/etapa05_sintetico_v1/*/pipeline_modelo.pkl`
- `governance/youtube/manifests/source=synthetic/run_id=etapa05_sintetico_v1/manifest_modelagem_gold.json`

### Testes, Type Checking e Gate Compose Final
- `.venv/bin/python -m pip check`: `No broken requirements found.` (exit 0 — **PASS**)
- `.venv/bin/mypy src tests`: `Success: no issues found in 45 source files` (exit 0 — **PASS**, modo `strict`, zero `Any`).
- `.venv/bin/pytest -k "not integracao"`: `42 passed` (exit 0 — **PASS** — inclui K-Means NumPy didático, tratamento de cluster vazio, anti-leakage, PCA opcional ligado/desligado/visualização, transdutividade DBSCAN/Hierárquico e bloqueio PyCaret sem fallback).
- `.venv/bin/pytest tests/test_integracao_*.py`: `4 passed` (exit 0 — **PASS**).
- Gate Compose final: `postgres`, `storage`, `mlflow-server`, `grafana`, `prometheus` em **`Up (healthy)`**; `loki`, `alloy` em `Up`; `create-bucket` em `Exited (0)`.

### Pendências e Limitações
1. `pycaret` permanece inativo no YAML (`sklearn` ativo) e não instalado neste ambiente Python 3.12.3; bloqueio explícito validado em teste sem fallback silencioso.
2. Nenhum modelo vencedor foi escolhido nesta etapa (avaliação comparativa e estabilidade ficam para a Etapa 06; seleção final e Model Card para a Etapa 07).

### Revalidação Retroativa com Dados Reais da YouTube Data API v3 (`source=youtube_api`, `run_id=youtube_api_v1`)
Autorizada explicitamente pelo usuário com a chave `YOUTUBE_API_KEY` carregada de `.env` (sem exposição de segredos e totalmente isolada de `source=synthetic`):
- **Etapa 02 (Real):** 16 canais PT-BR de tecnologia, **795 vídeos reais** coletados via `channels.list` (`forHandle`) → `playlistItems.list` → `videos.list` (`144` lives confirmadas, `112` vídeos curtos `<= 60s` preservados sem inferência indevida de Shorts, `4` com `view_count == 0`).
- **Etapa 03 (Real):** **650 vídeos válidos** integrados em `silver/youtube/integrated/video_channel/source=youtube_api/run_id=youtube_api_v1/` + **145 rejeitados** (`144 live_confirmada`, `1 idade_negativa`).
- **Etapa 04 (Real):** 650 vídeos com `video_age_days`, `engagement_rate` e `log_views` persistidos em `silver/youtube/features/engagement/source=youtube_api/run_id=youtube_api_v1/`.
- **Etapa 05 (Real):** 520 treino / 130 validação; **9 experimentos** registrados no MLflow Server (`http://localhost:5000`) e camada Gold (`source=youtube_api`, `modelo_vencedor_selecionado: false`):
  - `kmeans_padrao` (k=4, `StandardScaler`): Silhouette `0.4182`, DB `0.7845`, CH `434.62`, inércia `294.88`
  - `dbscan_padrao` (eps=0.5, `StandardScaler`): 2 clusters, 5 ruídos (`0.96%`), Silhouette `0.4536`, DB `0.4488`
  - `hierarchical_padrao` (Ward, k=4, `StandardScaler`): Silhouette `0.3944`, DB `0.8056`, CH `373.84`
  - `kmeans_sem_escalonamento`: Silhouette `0.5254`, DB `0.5819`, CH `1741.36`
  - `kmeans_MinMaxScaler`: Silhouette `0.4140`, DB `0.8293` | `kmeans_RobustScaler`: Silhouette `0.4093`, DB `0.8363`
  - `kmeans_k3`: Silhouette `0.4336` | `kmeans_k5`: Silhouette `0.3868` | `dbscan_eps035`: 4 clusters, 20 ruídos (`3.85%`), Silhouette `0.1477`
- **Validação final:** `mypy --strict src tests` (0 erros em 46 arquivos), `pytest` (42 unitários + 4 integração reais sobre `youtube_api_v1`), `pip check` (`PASS`) e gate Compose final (`PASS`).

## Complemento V1.1 — motores
Ler e validar YAML de motores e regra motores-processamento. Aplicar testes nativos pertinentes à etapa, registrar versões, compatibilidade e conversões; manter gate Compose e aprovação. Etapas documentais não exigem instalação prematura.

## Complemento V1.2 — pré-processamento
Ler `config/processamento.yaml`, seção `pre_processamento`, e a regra `motores-processamento.md`. Respeitar flags, ordem e parâmetros nativos; separar limpeza e transformações aprendidas; impedir data leakage e processamento duplicado no PyCaret. Aplicar validações pertinentes à etapa e registrar evidências.

## Complemento V1.3 — atributos
Ler `config/atributos.yaml` e a regra `motores-processamento.md`: criação e transformação independentes na etapa 04; redução dimensional opcional na etapa 05 ou somente visualização, sem duplicação. Validar flags e dependências, registrar evidências pertinentes e preservar gates Compose e aprovação. A configuração de redução foi removida de `pre_processamento.transformacoes_ml`; seleção de features permanece em `processamento.yaml`.
