# Etapa 03 — Preparação dos dados

## Objetivos e implementação
Normalizar tipos e timestamps; deduplicar por video_id e snapshot; distinguir métricas ausentes de zero; validar duração e contagens; integrar canais sem vazamento temporal; rejeitar inválidos e preservar outliers válidos.

## Entregáveis
Silver Parquet, relatório de qualidade, registros rejeitados.

## Critérios de aceitação
Schemas, idempotência, nulos e joins testados.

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

- **Data/hora (local):** 2026-12-01 21:02–21:07 (-03:00)
- **Estado ao término:** `AGUARDANDO_APROVACAO`
- **Run ID Silver:** `etapa03_sintetico_v1` (a partir de `run_id_bronze=etapa02_sintetico_v1`, `source=synthetic`, motor ativo `pandas`)

### Artefatos persistidos no RustFS (zero persistência local de dados)
- **Bucket `silver` (Parquet, compressão `snappy`):**
  - `youtube/normalized/videos/source=synthetic/run_id=etapa03_sintetico_v1/part-00001.parquet` (893 registros)
  - `youtube/normalized/channels/source=synthetic/run_id=etapa03_sintetico_v1/part-00001.parquet` (20 registros)
  - `youtube/normalized/playlists/source=synthetic/run_id=etapa03_sintetico_v1/part-00001.parquet` (20 registros)
  - `youtube/integrated/video_channel/source=synthetic/run_id=etapa03_sintetico_v1/part-00001.parquet` (893 registros)
  - `youtube/rejected/source=synthetic/run_id=etapa03_sintetico_v1/part-00001.parquet` (107 registros com coluna `motivo_rejeicao`)
- **Bucket `governance`:**
  - `youtube/quality_reports/source=synthetic/run_id=etapa03_sintetico_v1/qualidade_preparacao_silver.json`
  - `youtube/manifests/source=synthetic/run_id=etapa03_sintetico_v1/manifest_preparacao_silver.json`

### Resumo de Qualidade e Rejeições (`etapa03_sintetico_v1`)
- `videos_brutos`: 1010 | `duplicatas_removidas`: 10 | `videos_validos`: 893 | `videos_rejeitados`: 107 | `integrado_video_channel`: 893
- Motivos de rejeição: `live_confirmada`: 33 | `short_confirmado`: 67 | `contagem_negativa`: 7 (2 registros com `view_count < 0` coincidiram com live/short e receberam o motivo prioritário).
- Nulos nas colunas do dataset integrado: 0 em todas as 21 colunas; `view_count == 0` preservado sem imputação artificial; outliers válidos preservados; vídeos regulares curtos (`<= 60s`) preservados.

### Gate Docker Compose (Inicial e Final — sanitizado)
- `docker version`: `29.9.3 / 29.9.3` (exit 0 — **PASS**)
- `docker compose version`: `v5.7.0` (exit 0 — **PASS**)
- `docker compose config --quiet`: exit 0 (**PASS**)
- `docker compose --profile servico_ml --profile dashboard ps -a`: `postgres`, `storage`, `grafana`, `prometheus` em `Up (healthy)`; `loki`, `alloy` em `Up`; `create-bucket` em `Exited (0)`; `mlflow-server` permanece em `Restarting (2)` (pendência conhecida para Etapa 05).

### Testes, Paridade de Motores e Type Checking
- `.venv/bin/python -m pip check`: `No broken requirements found.` (exit 0 — **PASS**)
- `.venv/bin/mypy src tests`: `Success: no issues found in 26 source files` (exit 0 — **PASS**, modo `strict`, zero `Any`).
- `.venv/bin/pytest -k "not integracao"`: `18 passed` (exit 0 — **PASS** — incluindo paridade exata Pandas vs. Polars em casos de borda e dataset completo, distinção nulo vs. zero, preservação de outliers, join sem vazamento temporal, idempotência e flags de limpeza).
- `.venv/bin/pytest tests/test_integracao_rustfs.py tests/test_integracao_silver.py`: `2 passed` (exit 0 — **PASS** — leitura Bronze e escrita/leitura Silver Parquet no RustFS com Pandas e Polars).

### Pendências e Limitações
1. `mlflow-server` segue reiniciando por `--allowed-hosts` incompatível com `ghcr.io/mlflow/mlflow:v2.16.0` (a corrigir antes da Etapa 05).
2. `pycaret` permanece inativo no YAML e não instalado até a Etapa 05.
3. Transformações aprendidas (`imputacao`, `escalonamento`, etc.) não foram aplicadas na Etapa 03 por contrato (prevenção de data leakage; execução reservada à Etapa 05).

## Complemento V1.1 — motores
Ler e validar YAML de motores e regra motores-processamento. Aplicar testes nativos pertinentes à etapa, registrar versões, compatibilidade e conversões; manter gate Compose e aprovação. Etapas documentais não exigem instalação prematura.

## Complemento V1.2 — pré-processamento
Ler `config/processamento.yaml`, seção `pre_processamento`, e a regra `motores-processamento.md`. Respeitar flags, ordem e parâmetros nativos; separar limpeza e transformações aprendidas; impedir data leakage e processamento duplicado no PyCaret. Aplicar validações pertinentes à etapa e registrar evidências.

## Complemento V1.3 — atributos
Ler `config/atributos.yaml` e a regra `motores-processamento.md`: criação e transformação independentes na etapa 04; redução dimensional opcional na etapa 05 ou somente visualização, sem duplicação. Validar flags e dependências, registrar evidências pertinentes e preservar gates Compose e aprovação. A configuração de redução foi removida de `pre_processamento.transformacoes_ml`; seleção de features permanece em `processamento.yaml`.
